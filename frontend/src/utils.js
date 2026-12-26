export const FAMILY_LABEL = {
  Ridge: "Ridge regression",
  RandomForestRegressor: "Random forest",
  GradientBoostingRegressor: "Gradient boosting",
};

export const familyName = (model) => FAMILY_LABEL[model] ?? model;

export function fmt(value, digits = 1) {
  return typeof value === "number" && Number.isFinite(value) ? value.toFixed(digits) : "—";
}

export const money = (value) => "$" + Math.round(value).toLocaleString("en-US");

// rows must be sorted best first; returns the best row of every model family
export function bestPerFamily(rows) {
  const seen = new Map();
  rows.forEach((row) => {
    if (!seen.has(row.model)) seen.set(row.model, row);
  });
  return [...seen.values()];
}

export function paramsText(params) {
  const entries = Object.entries(params ?? {});
  return entries.length ? entries.map(([k, v]) => `${k} = ${v === null ? "None" : v}`).join(", ") : "default settings";
}

export function groupBy(items, keyFn) {
  const map = new Map();
  items.forEach((item) => {
    const key = keyFn(item);
    if (!map.has(key)) map.set(key, []);
    map.get(key).push(item);
  });
  return map;
}

// One short line describing a network's settings.
export function settingsText(p) {
  if (!p) return "—";
  return `${p.n_layers}×${p.hidden_units} units, dropout ${fmt(p.dropout, 2)}, lr ${Number(p.learning_rate).toPrecision(2)}, `
    + `wd ${Number(p.weight_decay).toExponential(0)}, batch ${p.batch_size}, ${p.epochs} epochs, ${p.loss}`;
}

export const SETTING_LABEL = {
  n_layers: "Hidden layers",
  hidden_units: "Units per layer",
  dropout: "Dropout",
  learning_rate: "Learning rate",
  weight_decay: "Weight decay",
  batch_size: "Batch size",
  epochs: "Epochs",
  loss: "Loss function",
};

export const argmin = (values) => values.reduce((best, v, i) => (v < values[best] ? i : best), 0);
