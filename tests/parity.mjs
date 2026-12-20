import { load } from "./read-model.mjs";
const ocean = load();
const output = [];
for (const [i, count] of [
  [0, 0],
  [43, 16],
  [96, 4],
  [155, 1],
  [224, 32],
  [312, 48],
  [390, 16],
  [416, 8],
]) {
  const sites = ocean.layouts.integrated.slice(0, count);
  const { estimate, sd, reference, rmse } = ocean.replay(i, sites);
  const suggestion =
    count === 16 ? await ocean.suggest(ocean.months[i], sites) : null;
  output.push({
    week: ocean.dates[i],
    sites,
    rmse,
    estimate: [...estimate],
    sd: [...sd],
    reference: [...reference],
    suggestion,
  });
}
console.log(JSON.stringify(output));
