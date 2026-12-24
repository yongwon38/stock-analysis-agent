import "./globals.css";
import AppShell from "./AppShell";
import { stageLabel } from "./stage";

export const metadata = {
  title: "주가 예측",
  description: "매일의 예측과 그 결과를 확인하는 화면",
  robots: { index: false, follow: false } // no login yet (user decision 2026-12-24)
};

export default function RootLayout({ children }) {
  return (
    <html lang="ko">
      <body>
        <AppShell stage={stageLabel()}>{children}</AppShell>
      </body>
    </html>
  );
}
