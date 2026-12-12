// Renders the real benchmark sample (assets/sample.js) with green-list tokens highlighted.
// Labels come from data-* attributes on #sample, so the same script serves every language.
{
  const box = document.getElementById("sample");
  const S = window.SAMPLE;
  if (box && S) {
    const t = box.dataset;
    const text = box.querySelector(".text");
    const prompt = box.querySelector(".prompt");
    const out = box.querySelector(".readout");
    const verdict = box.querySelector(".verdict");
    const fmt = (x, d) => x.toLocaleString(t.locale, { maximumFractionDigits: d, minimumFractionDigits: d });

    const show = (which) => {
      const d = S[which];
      prompt.textContent = t.prompt + " " + d.prompt;
      text.textContent = "";
      for (const [piece, g] of d.toks) {
        if (g === 1) {
          const s = document.createElement("span");
          s.className = "g";
          s.textContent = piece;
          text.appendChild(s);
        } else {
          text.appendChild(document.createTextNode(piece));
        }
      }
      const share = (100 * d.green) / d.scored;
      const cells = [
        [d.green + " / " + d.scored, t.green],
        [fmt(share, 0) + " %", t.share],
        [(d.z < 0 ? "−" : "") + fmt(Math.abs(d.z), 1), t.z],
      ];
      out.textContent = "";
      for (const [big, small] of cells) {
        const c = document.createElement("div");
        const b = document.createElement("b");
        const s = document.createElement("span");
        b.textContent = big;
        s.textContent = small;
        c.append(b, s);
        out.appendChild(c);
      }
      const marked = d.z >= 4;
      verdict.textContent = "";
      const v = document.createElement("strong");
      v.textContent = marked ? t.yes : t.no;
      verdict.append(v, document.createTextNode(" " + (marked ? t.yesNote : t.noNote)));
      for (const b of box.querySelectorAll(".seg button")) b.setAttribute("aria-pressed", String(b.dataset.show === which));
    };

    for (const b of box.querySelectorAll(".seg button")) b.addEventListener("click", () => show(b.dataset.show));
    show("wm");
  }
}
