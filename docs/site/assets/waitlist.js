// Waitlist without a third-party form service: opens the visitor's mail client with a prepared
// message. Nothing is sent from this page and nothing is stored in the browser.
//
// To switch to an EU-hosted form service later, set the form's `action` to the provider's
// endpoint, add method="post", and delete this script.
(function () {
  var form = document.getElementById("waitlist-form");
  if (!form) return;
  form.addEventListener("submit", function (ev) {
    ev.preventDefault();
    if (!form.reportValidity()) return;
    var to = form.getAttribute("data-mailto");
    var t = form.dataset;
    var email = form.elements["email"].value.trim();
    var company = form.elements["company"].value.trim();
    var interest = form.elements["interest"].value;
    var body = [
      t.lineIntro,
      "",
      t.lineEmail + ": " + email,
      t.lineCompany + ": " + (company || "-"),
      t.lineInterest + ": " + interest,
      "",
      t.lineConsent,
    ].join("\n");
    window.location.href = "mailto:" + to +
      "?subject=" + encodeURIComponent(t.subject) + "&body=" + encodeURIComponent(body);
    var done = document.getElementById("waitlist-done");
    if (done) done.hidden = false;
  });
})();
