// sm-generate: desktop generator / evaluator for Stratum Mark.
//
//   generate:  sm-generate -m model.gguf --key-file k.json --prompts prompts.jsonl -n 256 [--no-watermark]
//              writes one JSON object per prompt (JSONL) to --out (default stdout)
//   perplexity: sm-generate -m oracle.gguf --ppl generated.jsonl --out ppl.jsonl
//              scores each record's "tokens" (continuation) given its "prompt_tokens"
//
// Prompts file: JSONL with {"id": "...", "prompt": "..."} (or a plain text file with one prompt per line).
#include "stratum_mark_llama.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using json = nlohmann::json;

struct args_t {
    std::string model, key_file, prompts, out, ppl;
    bool  token_probs = false;   // --ppl: also write each token's log-probability ("lp") at temperature ppl_temp
    float ppl_temp    = 1.0f;
    std::string out_wm, out_plain;   // --interleave: per prompt both conditions, alternating order
    int   n_predict   = 256;
    int   n_ctx       = 4096;
    int   n_threads   = 0;
    int   n_gpu_layers = 0;
    uint32_t seed     = 1234;
    float temp        = 0.7f;
    int   top_k       = 40;
    float top_p       = 0.95f;
    bool  watermark   = true;
    bool  interleave  = false;
    bool  chat        = true;
    bool  ignore_eos  = false;
    float skip_margin = 15.0f;
    bool bias_special = false;   // old behaviour: special tokens biased like any other (for comparison)
    int loop_ngram = -1;         // -1: library default; 0: paper behaviour (no loop guard)
    // overrides of the key file parameters
    double gamma = -1, delta = -1, alpha = -1;
    int h = -1;
};

static void usage() {
    std::fprintf(stderr,
        "usage: sm-generate -m model.gguf [--key-file k.json] (--prompts p.jsonl | --ppl gen.jsonl)\n"
        "       [-n N] [--seed S] [--temp T] [--top-k K] [--top-p P] [--no-watermark] [--raw]\n"
        "       [--ignore-eos] [--gamma G] [--delta D] [--alpha A] [--h H] [--skip-margin M] [--bias-special] [--loop-ngram N] [--bias-repeats (= --loop-ngram 0)] [-t threads]\n"
        "       [-ngl layers] [-c n_ctx] [--out file.jsonl]\n"
        "       [--interleave wm.jsonl plain.jsonl]  both conditions per prompt, alternating order\n"
        "                                            (keeps thermal drift out of the overhead comparison)\n");
}

static bool parse(int argc, char ** argv, args_t & a) {
    for (int i = 1; i < argc; i++) {
        std::string s = argv[i];
        auto next = [&]() -> const char * {
            if (i + 1 >= argc) { usage(); std::exit(2); }
            return argv[++i];
        };
        if (s == "-m") a.model = next();
        else if (s == "--key-file") a.key_file = next();
        else if (s == "--prompts") a.prompts = next();
        else if (s == "--ppl") a.ppl = next();
        else if (s == "--token-probs") a.token_probs = true;
        else if (s == "--ppl-temp") a.ppl_temp = std::strtof(next(), nullptr);
        else if (s == "--out") a.out = next();
        else if (s == "-n") a.n_predict = std::atoi(next());
        else if (s == "-c") a.n_ctx = std::atoi(next());
        else if (s == "-t") a.n_threads = std::atoi(next());
        else if (s == "-ngl") a.n_gpu_layers = std::atoi(next());
        else if (s == "--seed") a.seed = (uint32_t) std::strtoul(next(), nullptr, 10);
        else if (s == "--temp") a.temp = std::strtof(next(), nullptr);
        else if (s == "--top-k") a.top_k = std::atoi(next());
        else if (s == "--top-p") a.top_p = std::strtof(next(), nullptr);
        else if (s == "--no-watermark") a.watermark = false;
        else if (s == "--interleave") { a.interleave = true; a.out_wm = next(); a.out_plain = next(); }
        else if (s == "--raw") a.chat = false;
        else if (s == "--ignore-eos") a.ignore_eos = true;
        else if (s == "--skip-margin") a.skip_margin = std::strtof(next(), nullptr);
        else if (s == "--bias-special") a.bias_special = true;
        else if (s == "--bias-repeats") a.loop_ngram = 0;
        else if (s == "--loop-ngram") a.loop_ngram = std::atoi(next());
        else if (s == "--gamma") a.gamma = std::strtod(next(), nullptr);
        else if (s == "--delta") a.delta = std::strtod(next(), nullptr);
        else if (s == "--h") a.h = std::atoi(next());
        else if (s == "--alpha") a.alpha = std::atof(next());
        else { usage(); return false; }
    }
    if (a.interleave && a.key_file.empty()) { usage(); return false; }
    return !a.model.empty() && (!a.prompts.empty() || !a.ppl.empty());
}

static std::vector<uint8_t> unhex(const std::string & s) {
    std::vector<uint8_t> out(s.size() / 2);
    for (size_t i = 0; i < out.size(); i++) out[i] = (uint8_t) std::stoul(s.substr(2 * i, 2), nullptr, 16);
    return out;
}

struct key_t_ {
    std::string key_id = "none";
    std::vector<uint8_t> secret;
    std::string scheme = "kgw";
    sm_kgw_params params = sm_kgw_default_params();
    sm_gumbel_params gumbel = sm_gumbel_default_params();
};

static key_t_ load_key(const std::string & path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open key file " + path);
    json j = json::parse(f);
    const std::string scheme = j.value("scheme", "");
    const int version = j.value("version", 0);
    if (!((scheme == SM_SCHEME_KGW && version == SM_KGW_VERSION) || (scheme == SM_SCHEME_GUMBEL && version == SM_GUMBEL_VERSION))) {
        throw std::runtime_error("unsupported key scheme/version");
    }
    key_t_ k;
    k.scheme = scheme;
    k.key_id = j.at("key_id").get<std::string>();
    k.secret = unhex(j.at("secret").get<std::string>());
    if (j.contains("params")) {
        const auto & p = j["params"];
        k.params.gamma = p.value("gamma", k.params.gamma);
        k.params.delta = p.value("delta", k.params.delta);
        k.params.h     = p.value("h", k.params.h);
        k.gumbel.alpha = p.value("alpha", k.gumbel.alpha);
        k.gumbel.h     = p.value("h", k.gumbel.h);
    }
    return k;
}

static std::vector<json> read_jsonl_or_lines(const std::string & path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::vector<json> out;
    std::string line;
    int i = 0;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        if (line[0] == '{') {
            out.push_back(json::parse(line));
        } else {
            out.push_back(json{{"id", std::to_string(i)}, {"prompt", line}});
        }
        i++;
    }
    return out;
}

static std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & s, bool add_special, bool parse_special) {
    int n = -llama_tokenize(vocab, s.c_str(), (int32_t) s.size(), nullptr, 0, add_special, parse_special);
    std::vector<llama_token> t(std::max(n, 0));
    if (n > 0) llama_tokenize(vocab, s.c_str(), (int32_t) s.size(), t.data(), n, add_special, parse_special);
    return t;
}

static std::string detok(const llama_vocab * vocab, const std::vector<llama_token> & t) {
    std::string out(t.size() * 16 + 16, '\0');
    int n = llama_detokenize(vocab, t.data(), (int32_t) t.size(), out.data(), (int32_t) out.size(), false, false);
    if (n < 0) {
        out.resize(-n);
        n = llama_detokenize(vocab, t.data(), (int32_t) t.size(), out.data(), (int32_t) out.size(), false, false);
    }
    out.resize(std::max(n, 0));
    return out;
}

static std::string apply_chat(const llama_model * model, const std::string & user) {
    const char * tmpl = llama_model_chat_template(model, nullptr);
    if (!tmpl) return user;
    llama_chat_message msg = {"user", user.c_str()};
    std::vector<char> buf(user.size() * 2 + 1024);
    int n = llama_chat_apply_template(tmpl, &msg, 1, true, buf.data(), (int32_t) buf.size());
    if (n < 0) return user;
    if (n > (int) buf.size()) {
        buf.resize(n);
        n = llama_chat_apply_template(tmpl, &msg, 1, true, buf.data(), (int32_t) buf.size());
    }
    return std::string(buf.data(), n);
}

static void batch_fill(llama_batch_ext * b, const llama_token * toks, int n, llama_pos pos0, bool all_logits) {
    llama_batch_ext_clear(b);
    for (int i = 0; i < n; i++) {
        const int32_t idx = llama_batch_ext_add_token(b, 0, toks[i]);
        const llama_pos pos = pos0 + i;
        llama_batch_ext_set_pos(b, idx, &pos);
        if (all_logits) llama_batch_ext_set_output_logits(b, idx, true);
    }
    if (!all_logits) llama_batch_ext_set_output_logits(b, n - 1, true);
}

static llama_sampler * make_chain(const args_t & a, bool watermark, const key_t_ & key, const llama_vocab * vocab, uint32_t seed) {
    auto cp = llama_sampler_chain_default_params();
    cp.no_perf = false;
    llama_sampler * chain = llama_sampler_chain_init(cp);
    if (a.ignore_eos) {
        std::vector<llama_logit_bias> bias;
        for (llama_token t = 0; t < llama_vocab_n_tokens(vocab); t++) {
            if (llama_vocab_is_eog(vocab, t)) bias.push_back({t, -INFINITY});
        }
        llama_sampler_chain_add(chain, llama_sampler_init_logit_bias(llama_vocab_n_tokens(vocab), (int32_t) bias.size(), bias.data()));
    }
    const bool gumbel = watermark && key.scheme == SM_SCHEME_GUMBEL;
    if (watermark && !gumbel) {
        stratum_mark_sampler_params p = stratum_mark_sampler_default_params();
        p.kgw = key.params;
        p.skip_margin = a.skip_margin;
        if (a.loop_ngram >= 0) p.loop_ngram = (uint32_t) a.loop_ngram;
        llama_sampler * wm = stratum_mark_sampler_init(key.secret.data(), key.secret.size(), &p);
        if (!wm) throw std::runtime_error("invalid watermark parameters");
        if (!a.bias_special) stratum_mark_sampler_set_vocab(wm, vocab);
        llama_sampler_chain_add(chain, wm);
    }
    if (a.temp <= 0.0f) {
        llama_sampler_chain_add(chain, llama_sampler_init_greedy());
    } else {
        llama_sampler_chain_add(chain, llama_sampler_init_top_k(a.top_k));
        llama_sampler_chain_add(chain, llama_sampler_init_top_p(a.top_p, 1));
        llama_sampler_chain_add(chain, llama_sampler_init_temp(a.temp));
        if (gumbel) {
            stratum_mark_gumbel_sampler_params gp = stratum_mark_gumbel_sampler_default_params();
            gp.gumbel = key.gumbel;
            gp.seed = seed;
            llama_sampler * wm = stratum_mark_gumbel_sampler_init(key.secret.data(), key.secret.size(), &gp);
            if (!wm) throw std::runtime_error("invalid watermark parameters");
            llama_sampler_chain_add(chain, wm);   // selects the token, in place of dist
        } else {
            llama_sampler_chain_add(chain, llama_sampler_init_dist(seed));
        }
    }
    return chain;
}

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static int run_generate(const args_t & a, llama_model * model, llama_context * ctx, std::ostream & out) {
    const llama_vocab * vocab = llama_model_get_vocab(model);
    key_t_ key;
    if (!a.key_file.empty()) key = load_key(a.key_file);
    else if (a.watermark || a.interleave) throw std::runtime_error("--key-file required unless --no-watermark");
    if (a.gamma > 0) key.params.gamma = a.gamma;
    if (a.delta >= 0) key.params.delta = a.delta;
    if (a.h > 0) key.params.h = key.gumbel.h = (uint32_t) a.h;
    if (a.alpha >= 0) key.gumbel.alpha = a.alpha;

    std::ofstream f_wm, f_plain;
    std::ostream * out_wm = &out, * out_plain = &out;
    if (a.interleave) {
        f_wm.open(a.out_wm);
        f_plain.open(a.out_plain);
        out_wm = &f_wm;
        out_plain = &f_plain;
    }
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    auto prompts = read_jsonl_or_lines(a.prompts);
    int idx = 0;
    for (auto & rec : prompts) {
        const std::string user = rec.at("prompt").get<std::string>();
        const std::string full = a.chat ? apply_chat(model, user) : user;
        auto ptoks = tokenize(vocab, full, true, true);
        if ((int) ptoks.size() + a.n_predict > a.n_ctx) {
            std::fprintf(stderr, "skipping prompt %d: too long\n", idx);
            continue;
        }
        auto run_one = [&](bool wm, std::ostream & dst, int order) {
            llama_memory_clear(llama_get_memory(ctx), true);
            const uint32_t seed = a.seed + (uint32_t) idx * 7919u;
            llama_sampler * chain = make_chain(a, wm, key, vocab, seed);
            for (auto t : ptoks) llama_sampler_accept(chain, t);   // prompt context for the watermark

            const double t0 = now_ms();
            batch_fill(batch, ptoks.data(), (int) ptoks.size(), 0, false);
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) throw std::runtime_error("decode failed");
            const double t_prompt = now_ms() - t0;
            llama_pos pos = (llama_pos) ptoks.size();
            std::vector<llama_token> gen;
            const double t1 = now_ms();
            llama_perf_sampler_reset(chain);
            bool eog = false;
            for (int i = 0; i < a.n_predict; i++) {
                llama_token t = llama_sampler_sample(chain, ctx, -1);  // also calls accept
                if (llama_vocab_is_eog(vocab, t)) { eog = true; break; }
                gen.push_back(t);
                batch_fill(batch, &t, 1, pos++, false);
                if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) throw std::runtime_error("decode failed");
            }
            const double t_gen = now_ms() - t1;
            const auto perf = llama_perf_sampler(chain);

            json o;
            o["id"] = rec.value("id", std::to_string(idx));
            o["prompt"] = user;
            o["prompt_tokens"] = ptoks;
            o["tokens"] = gen;
            o["text"] = detok(vocab, gen);
            o["n_gen"] = gen.size();
            o["eog"] = eog;
            o["watermark"] = wm;
            o["key_id"] = wm ? key.key_id : "";
            o["params"] = key.scheme == SM_SCHEME_GUMBEL
                ? json{{"scheme", key.scheme}, {"alpha", key.gumbel.alpha}, {"h", key.gumbel.h}}
                : json{{"scheme", key.scheme}, {"gamma", key.params.gamma}, {"delta", key.params.delta}, {"h", key.params.h}};
            o["params"].update(json{
                           {"temp", a.temp}, {"top_k", a.top_k}, {"top_p", a.top_p}, {"seed", seed},
                           {"skip_margin", a.skip_margin}, {"bias_special", a.bias_special}, {"loop_ngram", a.loop_ngram}});
            o["timing"] = {{"prompt_ms", t_prompt}, {"gen_ms", t_gen},
                           {"tok_s", gen.empty() ? 0.0 : 1000.0 * gen.size() / t_gen},
                           {"sample_ms", perf.t_sample_ms}, {"n_sample", perf.n_sample}};
            if (wm) {
                stratum_mark_sampler_stats st;
                if (stratum_mark_sampler_get_stats(stratum_mark_sampler_find(chain), &st)) {
                    o["sampler"] = {{"n_apply", st.n_apply}, {"n_biased", st.n_biased},
                                    {"n_no_context", st.n_no_context}, {"n_evaluated", st.n_evaluated},
                                    {"n_candidates", st.n_candidates},
                                    {"n_loop_unbiased", st.n_loop_unbiased},
                                    {"n_key2", st.n_key2}, {"n_repeat_plain", st.n_repeat_plain}};
                }
            }
            o["order"] = order;
            dst << o.dump() << "\n";
            dst.flush();
            llama_sampler_free(chain);
        };
        if (a.interleave) {
            const bool wm_first = (idx % 2) == 1;
            run_one(wm_first, wm_first ? *out_wm : *out_plain, 0);
            run_one(!wm_first, wm_first ? *out_plain : *out_wm, 1);
        } else {
            run_one(a.watermark, out, 0);
        }
        idx++;
    }
    llama_batch_ext_free(batch);
    return 0;
}

// Mean negative log-likelihood of a continuation under this (oracle) model.
// Records either carry "prompt" + "text" (tokenized here with the oracle's own vocabulary and chat
// template, so outputs of models with other tokenizers are comparable), or "prompt_tokens" + "tokens".
static int run_ppl(const args_t & a, llama_model * model, llama_context * ctx, std::ostream & out) {
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    auto recs = read_jsonl_or_lines(a.ppl);
    for (auto & rec : recs) {
        std::vector<llama_token> pt, ct;
        if (rec.contains("text")) {
            const std::string user = rec.value("prompt", "");
            // no prompt (detection side): condition on BOS / an empty chat turn only
            pt = tokenize(vocab, a.chat ? apply_chat(model, user) : user, true, true);
            if (pt.empty()) pt.push_back(llama_vocab_bos(vocab));
            ct = tokenize(vocab, rec.at("text").get<std::string>(), false, false);
        } else {
            pt = rec.at("prompt_tokens").get<std::vector<llama_token>>();
            ct = rec.at("tokens").get<std::vector<llama_token>>();
        }
        json o;
        o["id"] = rec.value("id", "");
        if (ct.empty() || pt.empty() || (int) (pt.size() + ct.size()) > a.n_ctx) {
            o["nll"] = nullptr;
            out << o.dump() << "\n";
            continue;
        }
        llama_memory_clear(llama_get_memory(ctx), true);
        std::vector<llama_token> all(pt);
        all.insert(all.end(), ct.begin(), ct.end());
        // logits for every position, then read those predicting the continuation
        batch_fill(batch, all.data(), (int) all.size() - 1, 0, true);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) throw std::runtime_error("decode failed");
        double nll = 0.0;
        std::vector<float> lps;
        for (size_t i = 0; i < ct.size(); i++) {
            const int pos = (int) pt.size() - 1 + (int) i;
            const float * lg = llama_get_logits_ith(ctx, pos);
            float mx = -INFINITY;
            for (int v = 0; v < n_vocab; v++) mx = std::max(mx, lg[v]);
            double se = 0.0;
            for (int v = 0; v < n_vocab; v++) se += std::exp((double) lg[v] - mx);
            nll += -((double) lg[ct[i]] - mx - std::log(se));
            if (a.token_probs) {
                const double t = a.ppl_temp > 0.0f ? a.ppl_temp : 1.0;
                double st = 0.0;
                for (int v = 0; v < n_vocab; v++) st += std::exp(((double) lg[v] - mx) / t);
                lps.push_back((float) (((double) lg[ct[i]] - mx) / t - std::log(st)));
            }
        }
        if (a.token_probs) o["lp"] = lps;
        o["n"] = ct.size();
        o["nll"] = nll / ct.size();
        o["ppl"] = std::exp(nll / ct.size());
        out << o.dump() << "\n";
        out.flush();
    }
    llama_batch_ext_free(batch);
    return 0;
}

static void quiet_log(enum ggml_log_level level, const char * text, void *) {
    if (level >= GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr);
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    args_t a;
    if (!parse(argc, argv, a)) { usage(); return 2; }
    llama_log_set(quiet_log, nullptr);
    ggml_backend_load_all();   // no-op for static backends; needed with GGML_BACKEND_DL (Android builds)
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = a.n_gpu_layers;
    llama_model * model = llama_model_load_from_file(a.model.c_str(), mp);
    if (!model) { std::fprintf(stderr, "failed to load %s\n", a.model.c_str()); return 1; }
    auto cp = llama_context_default_params();
    cp.n_ctx = a.n_ctx;
    cp.n_batch = a.n_ctx;
    cp.n_ubatch = std::min(a.n_ctx, 512);
    cp.no_perf = false;
    if (a.n_threads > 0) { cp.n_threads = a.n_threads; cp.n_threads_batch = a.n_threads; }
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { std::fprintf(stderr, "failed to create context\n"); return 1; }

    std::ofstream fout;
    std::ostream * out = &std::cout;
    if (!a.out.empty()) { fout.open(a.out); out = &fout; }
    int rc = 0;
    try {
        rc = a.ppl.empty() ? run_generate(a, model, ctx, *out) : run_ppl(a, model, ctx, *out);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        rc = 1;
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return rc;
}
