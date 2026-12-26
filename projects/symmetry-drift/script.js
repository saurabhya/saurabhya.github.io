const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
const exampleNoise = .2;

function setWireWidths(sketch, incoming, outgoing) {
  sketch.style.setProperty("--incoming-width", (2.4 * incoming).toFixed(3));
  sketch.style.setProperty("--outgoing-width", (2.4 * outgoing).toFixed(3));
}

const perturbation = document.querySelector("#perturbation-demo");
const phaseButtons = perturbation.querySelectorAll("[data-np-phase]");
const pulse = perturbation.querySelector(".np-pulse");
const npActivation = document.querySelector("#np-activation");
const npOutput = document.querySelector("#np-output");
const npSketchOutput = document.querySelector("#np-sketch-output");
const npLossLabel = document.querySelector("#np-loss-label");
const npLoss = document.querySelector("#np-loss");
const npStatus = document.querySelector("#np-status");

for (const button of phaseButtons) {
  button.addEventListener("click", () => {
    const phase = button.dataset.npPhase;
    const baseline = 1;
    const noise = phase === "clean" ? 0 : exampleNoise;
    const activation = baseline + noise;
    const output = Math.max(0, activation);
    const target = 1.4;
    const loss = (output - target) ** 2 / 2;
    const reading = phase === "compare" ? loss - (baseline - target) ** 2 / 2 : loss;
    const label = phase === "compare" ? "Loss change" : "Loss";
    const displayedOutput = output.toFixed(1);

    perturbation.dataset.phase = phase;
    for (const control of phaseButtons) {
      control.setAttribute("aria-pressed", String(control === button));
    }
    npActivation.textContent = activation.toFixed(1);
    npOutput.textContent = displayedOutput;
    npSketchOutput.textContent = displayedOutput;
    npLossLabel.textContent = label;
    npLoss.textContent = reading.toFixed(3).replace("-", "\u2212");
    npStatus.textContent = `Before ReLU ${activation.toFixed(1)}. Output ${displayedOutput}. ${label} ${reading.toFixed(3)}.`;

    pulse.getAnimations().forEach(animation => animation.cancel());
    if (phase !== "compare" && !reducedMotion.matches) {
      pulse.animate(
        [
          { strokeDashoffset: ".13", opacity: 0 },
          { opacity: 1, offset: .1 },
          { opacity: 1, offset: .85 },
          { strokeDashoffset: "-.88", opacity: 0 },
        ],
        { duration: 840 },
      );
    }
  });
}
perturbation.querySelector(".phase-controls").hidden = false;

const scaleInput = document.querySelector("#orbit-scale");
const scaleValue = document.querySelector("#scale-value");
const incomingValue = document.querySelector("#incoming-value");
const outgoingValue = document.querySelector("#outgoing-value");
const chargeValue = document.querySelector("#charge-value");
const outputValue = document.querySelector("#output-value");
const orbitSketchOutput = document.querySelector("#orbit-sketch-output");
const orbitStatus = document.querySelector("#orbit-status");
const marker = document.querySelector("#orbit-marker");
const guide = document.querySelector("#orbit-guide");
const network = document.querySelector("#orbit-network");
const playButton = document.querySelector("#orbit-play");
const playLabel = playButton.querySelector("span");
const playIcon = playButton.querySelector(".play-icon");
const pauseIcon = playButton.querySelector(".pause-icon");
let orbitFrame = null;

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
  scaleInput.setAttribute("aria-valuetext", `Scale ${displayedScale}; incoming ${incoming.toFixed(2)}; outgoing ${outgoing.toFixed(2)}; charge ${displayedCharge}; output ${displayedOutput}`);
  incomingValue.textContent = incoming.toFixed(2);
  outgoingValue.textContent = outgoing.toFixed(2);
  chargeValue.textContent = displayedCharge;
  outputValue.textContent = displayedOutput;
  orbitSketchOutput.textContent = displayedOutput;
  marker.setAttribute("transform", `translate(${x} ${y})`);
  guide.setAttribute("d", `M${x} 220V${y}H61`);
  setWireWidths(network, incoming, outgoing);
}

function setPlaybackLabel(playing) {
  playLabel.textContent = playing ? "Pause orbit" : "Play orbit";
  playIcon.toggleAttribute("hidden", playing);
  pauseIcon.toggleAttribute("hidden", !playing);
}

function stopOrbit() {
  if (orbitFrame === null) return;
  cancelAnimationFrame(orbitFrame);
  orbitFrame = null;
  setPlaybackLabel(false);
}

function playOrbit() {
  const startValue = scaleInput.valueAsNumber;
  const phase = Math.asin(startValue);
  const duration = 6400;
  let startTime;

  function tick(now) {
    startTime ??= now;
    const progress = (now - startTime) / duration;
    if (progress >= 1) {
      scaleInput.valueAsNumber = startValue;
      updateOrbit();
      stopOrbit();
      orbitStatus.textContent = "Orbit complete. The output stayed at 1.00.";
      return;
    }

    const previous = scaleInput.valueAsNumber;
    scaleInput.valueAsNumber = Math.sin(phase + 2 * Math.PI * progress);
    if (scaleInput.valueAsNumber !== previous) updateOrbit();
    orbitFrame = requestAnimationFrame(tick);
  }

  orbitStatus.textContent = "";
  setPlaybackLabel(true);
  orbitFrame = requestAnimationFrame(tick);
}

scaleInput.addEventListener("input", () => {
  stopOrbit();
  orbitStatus.textContent = "";
  updateOrbit();
});
playButton.addEventListener("click", () => {
  if (orbitFrame !== null) {
    stopOrbit();
  } else if (!reducedMotion.matches) {
    playOrbit();
  }
});
document.querySelector("#orbit-reset").addEventListener("click", () => {
  stopOrbit();
  scaleInput.value = scaleInput.defaultValue;
  updateOrbit();
  orbitStatus.textContent = "Starting weights restored. Charge zero; output unchanged.";
});
updateOrbit();
document.querySelector(".orbit-controls").hidden = false;

const dampingReplay = document.querySelector("#damping-replay");
const dampingNetwork = document.querySelector("#damping-network");
const dampingIncoming = document.querySelector("#damping-incoming");
const dampingOutgoing = document.querySelector("#damping-outgoing");
const dampingCharge = document.querySelector("#damping-charge");
const dampingOutput = document.querySelector("#damping-output");
const dampingSketchOutput = document.querySelector("#damping-sketch-output");
const dampingProbe = document.querySelector("#damping-probe");
const dampingProbeTrack = document.querySelector("#damping-probe-track");
const dampingStatus = document.querySelector("#damping-status");
const driftedCharge = 2 ** 2 - .5 ** 2;
const targetCharge = driftedCharge / 2;
let dampingFrame = null;

function updateDamping(charge) {
  // The squared norms have product 1, so the incoming squared norm solves u - 1/u = charge.
  const incoming = Math.sqrt((charge + Math.hypot(charge, 2)) / 2);
  const outgoing = 1 / incoming;
  const output = outgoing * Math.max(0, incoming);
  const probeResponse = outgoing * Math.max(0, incoming + exampleNoise) - output;
  const displayedOutput = output.toFixed(2);

  setWireWidths(dampingNetwork, incoming, outgoing);
  dampingIncoming.textContent = incoming.toFixed(2);
  dampingOutgoing.textContent = outgoing.toFixed(2);
  dampingCharge.textContent = `+${charge.toFixed(2)}`;
  dampingOutput.textContent = displayedOutput;
  dampingSketchOutput.textContent = displayedOutput;
  dampingProbe.textContent = `+${probeResponse.toFixed(3)}`;
  dampingProbeTrack.style.setProperty("--probe-fill", `${(100 * probeResponse / exampleNoise).toFixed(3)}%`);
}

function finishDamping() {
  cancelAnimationFrame(dampingFrame);
  dampingFrame = null;
  updateDamping(targetCharge);
  dampingStatus.textContent = `Charge reduced to ${dampingCharge.textContent}; clean output stayed at ${dampingOutput.textContent}.`;
}

dampingReplay.addEventListener("click", () => {
  if (reducedMotion.matches) return;
  if (dampingFrame !== null) cancelAnimationFrame(dampingFrame);
  dampingStatus.textContent = "";
  updateDamping(driftedCharge);
  let startTime;

  function tick(now) {
    startTime ??= now;
    const progress = (now - startTime) / 1500;
    if (progress >= 1) {
      finishDamping();
      return;
    }

    const eased = progress ** 2 * (3 - 2 * progress);
    updateDamping(driftedCharge + eased * (targetCharge - driftedCharge));
    dampingFrame = requestAnimationFrame(tick);
  }

  dampingFrame = requestAnimationFrame(tick);
});

function syncMotionPreference() {
  playButton.hidden = reducedMotion.matches;
  dampingReplay.hidden = reducedMotion.matches;
  if (reducedMotion.matches) {
    stopOrbit();
    pulse.getAnimations().forEach(animation => animation.cancel());
    if (dampingFrame !== null) finishDamping();
  }
}

syncMotionPreference();
reducedMotion.addEventListener("change", syncMotionPreference);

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
