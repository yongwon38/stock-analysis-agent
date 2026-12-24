import { readFileSync } from "node:fs";
import { join } from "node:path";

const NAMES = { S0: "연구 단계", S1: "백테스트 단계", S2: "모의투자 단계", S3: "실계좌 소액 단계", S4: "실계좌 운영 단계" };

/** Read at build time; the stage file itself is changed by the user only. */
export function stageLabel() {
  const text = readFileSync(join(process.cwd(), "config", "stage.yaml"), "utf8");
  const id = text.match(/^\s*\w*stage\w*:\s*["']?(S[0-4])\b/m)?.[1];
  return NAMES[id] || "단계 확인 필요";
}
