const tiers = {
  A: {
    tier: "Tier A · Behavior only",
    result: "INCONCLUSIVE",
    support: "Limited data support",
    qualifier: "Experimental screening signal · Not a diagnosis",
    blocks: ["Behavior"],
    reasons: ["Low activity pattern", "Limited body and laboratory information"],
    primary: "Add two short moderate-activity sessions this week.",
    secondary: "Replace one longer sitting period with a brief movement break.",
    rationale: "These actions use observed behavior gaps and federal physical-activity guidance. They do not depend on the model treating age or BMI as something to change.",
    metrics: {"Development cohort": "9,478", "ROC-AUC": "0.648", "PR-AUC": "0.465", "Brier score": "0.212"},
    limitation: "Behavior-only discrimination did not pass the project's conservative prototype gate, so the risk result abstains.",
    fill: 25
  },
  AB: {
    tier: "Tier AB · Behavior + context",
    result: "ELEVATED",
    support: "Moderate data support",
    qualifier: "Simulated result using a validated tier layout · Not a diagnosis",
    blocks: ["Behavior", "Context"],
    reasons: ["Low activity pattern", "Age-related background context"],
    primary: "Add two short moderate-activity sessions this week.",
    secondary: "Replace one longer sitting period with a brief movement break.",
    rationale: "The action still comes from observed behavior. Age can alter the screening signal but never becomes an action.",
    metrics: {"Development cohort": "9,478", "ROC-AUC": "0.721", "PR-AUC": "0.540", "Brier score": "0.196"},
    limitation: "The displayed ELEVATED label is simulated because a product threshold and calibrated probability have not been selected.",
    fill: 50
  },
  ABC: {
    tier: "Tier ABC · Behavior + context + BMI",
    result: "ELEVATED",
    support: "Stronger data support",
    qualifier: "Simulated measurement-supported signal · Not a diagnosis",
    blocks: ["Behavior", "Context", "Body measurement"],
    reasons: ["Body measurement raised the screening signal", "Low activity pattern"],
    primary: "Add two short moderate-activity sessions this week.",
    secondary: "Replace one longer sitting period with a brief movement break.",
    rationale: "BMI supports the assessment but is not presented as a causal explanation. The action comes from observed activity and sedentary behavior.",
    metrics: {"Development cohort": "9,425", "ROC-AUC": "0.839", "PR-AUC": "0.684", "Brier score": "0.157"},
    limitation: "BMI is strongly related to the waist component of the current outcome. This tier must remain separately named and leakage-audited.",
    fill: 75
  },
  D2: {
    tier: "Tier D2 · Partial clinical information",
    result: "ELEVATED",
    support: "Measurement-supported",
    qualifier: "Simulated partial-information screening · Not future-risk prediction",
    blocks: ["Body measurement", "Laboratory measurements"],
    reasons: ["Observed waist measurement", "Observed glucose-related measurement"],
    primary: "Review the measured result with a qualified health professional.",
    secondary: "Continue with the observed behavior action plan if it is safe for you.",
    rationale: "This tier estimates the project-defined five-component status from incomplete measurements. It does not recommend medication or claim a diagnosis.",
    metrics: {"Development cohort": "5,048 complete cases", "ROC-AUC": "0.830", "PR-AUC": "0.652", "Brier score": "0.158"},
    limitation: "Blood-pressure inputs are excluded while the team decision remains unresolved. The displayed risk label is simulated because no product threshold is locked.",
    fill: 88
  }
};

const allBlocks = ["Behavior", "Context", "Body measurement", "Laboratory measurements", "Connected longitudinal data"];

function render(tierKey) {
  const tier = tiers[tierKey];
  document.querySelector("#risk-result").textContent = tier.result;
  document.querySelector("#support-label").textContent = tier.support;
  document.querySelector("#qualifier").textContent = tier.qualifier;
  document.querySelector("#tier-code").textContent = tier.tier;
  document.querySelector("#primary-action").textContent = tier.primary;
  document.querySelector("#secondary-action").textContent = tier.secondary;
  document.querySelector("#action-rationale").textContent = tier.rationale;
  document.querySelector("#limitation-detail").textContent = tier.limitation;
  document.querySelector("#meter-fill").style.width = `${tier.fill}%`;

  document.querySelector("#reasons").replaceChildren(...tier.reasons.slice(0, 2).map(reason => {
    const item = document.createElement("li");
    item.textContent = reason;
    return item;
  }));

  document.querySelector("#data-blocks").replaceChildren(...allBlocks.map(block => {
    const item = document.createElement("div");
    item.className = `block ${tier.blocks.includes(block) ? "used" : ""}`;
    item.textContent = `${tier.blocks.includes(block) ? "✓" : "○"} ${block}`;
    return item;
  }));

  const details = document.querySelector("#validation-details");
  details.replaceChildren();
  Object.entries(tier.metrics).forEach(([label, value]) => {
    const term = document.createElement("dt");
    const description = document.createElement("dd");
    term.textContent = label;
    description.textContent = value;
    details.append(term, description);
  });
}

document.querySelector("#tier-select").addEventListener("change", event => render(event.target.value));
render("A");
