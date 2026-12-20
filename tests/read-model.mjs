import fs from "node:fs";
import { createOcean } from "../docs/model.mjs";

export function load() {
  const data = (path) =>
    fs.readFileSync(new URL("../docs/" + path, import.meta.url));
  const binary = (path) => {
    const bytes = data(path);
    return bytes.buffer.slice(
      bytes.byteOffset,
      bytes.byteOffset + bytes.byteLength,
    );
  };
  return createOcean(
    JSON.parse(data("model.json")),
    binary("basis.bin"),
    binary("archive.bin"),
  );
}
