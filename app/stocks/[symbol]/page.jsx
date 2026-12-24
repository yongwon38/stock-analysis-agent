import { notFound } from "next/navigation";
import StockView from "./StockView";

const STOCKS = { "005930": { name: "삼성전자", market: "코스피" } };

export const dynamicParams = false;
export const generateStaticParams = () => Object.keys(STOCKS).map((symbol) => ({ symbol }));
export const generateMetadata = ({ params }) => ({ title: `${STOCKS[params.symbol]?.name || "종목"} | 주가 예측` });

export default function StockPage({ params }) {
  const stock = STOCKS[params.symbol];
  if (!stock) notFound();
  return <StockView symbol={params.symbol} name={stock.name} market={stock.market} />;
}
