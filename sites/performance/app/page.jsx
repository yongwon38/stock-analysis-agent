import data from "../../../app/performance/performance.json";
import PerformanceView from "../../../app/performance/PerformanceView";

export default function Page() {
  return <PerformanceView data={data} standalone />;
}
