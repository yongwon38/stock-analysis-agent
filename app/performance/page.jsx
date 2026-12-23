import data from "./performance.json";
import PerformanceView from "./PerformanceView";

export const metadata = { title: "모델 성능 | Stock Analysis Agent" };

export default function PerformancePage() {
  return <PerformanceView data={data} />;
}
