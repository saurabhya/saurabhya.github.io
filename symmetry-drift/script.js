const scaleInput = document.querySelector("#orbit-scale");
const scaleValue = document.querySelector("#scale-value");
const incomingValue = document.querySelector("#incoming-value");
const outgoingValue = document.querySelector("#outgoing-value");
const chargeValue = document.querySelector("#charge-value");
const outputValue = document.querySelector("#output-value");
const orbitStatus = document.querySelector("#orbit-status");
const marker = document.querySelector("#orbit-marker");
const guide = document.querySelector("#orbit-guide");

function updateOrbit() {
  const scale = 2 ** scaleInput.valueAsNumber;
  const incoming = 1 / scale;
  const outgoing = scale;
  const charge = incoming ** 2 - outgoing ** 2;
  const output = outgoing * Math.max(0, incoming);
  const displayedScale = scale.toFixed(2);
  const displayedCharge = `${charge > 0 ? "+" : ""}${charge.toFixed(2)}`;
  const displayedOutput = output.toFixed(2);
  const x = (61 + incoming * 154).toFixed(2);
  const y = (220 - outgoing * 86).toFixed(2);

  scaleValue.textContent = `c = ${displayedScale}`;
  scaleInput.setAttribute("aria-valuetext", `Scale ${displayedScale}; charge ${displayedCharge}; output ${displayedOutput}`);
  incomingValue.textContent = incoming.toFixed(2);
  outgoingValue.textContent = outgoing.toFixed(2);
  chargeValue.textContent = displayedCharge;
  outputValue.textContent = displayedOutput;
  marker.setAttribute("transform", `translate(${x} ${y})`);
  guide.setAttribute("d", `M${x} 220V${y}H61`);
}

scaleInput.addEventListener("input", () => {
  orbitStatus.textContent = "";
  updateOrbit();
});
document.querySelector("#orbit-reset").addEventListener("click", () => {
  scaleInput.value = scaleInput.defaultValue;
  updateOrbit();
  orbitStatus.textContent = "Starting weights restored. Charge zero; output unchanged.";
});
updateOrbit();
document.querySelector(".orbit-controls").hidden = false;

const publicPaperUrl = document.body.dataset.paperUrl.trim();
if (publicPaperUrl) {
  if (URL.canParse(publicPaperUrl) && /^https?:\/\//i.test(publicPaperUrl)) {
    const url = new URL(publicPaperUrl);
    for (const link of document.querySelectorAll("[data-paper-link]")) {
      link.href = url.href;
      link.hidden = false;
    }
    document.querySelector("#paper-status").hidden = true;
  } else {
    document.querySelector("#paper-status").textContent = "Public paper link unavailable";
    console.error("Set data-paper-url to an absolute HTTP or HTTPS URL.");
  }
}
