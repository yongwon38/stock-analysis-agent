import "./globals.css";
import AppShell from "./AppShell";
import { stageLabel } from "./stage";
import { THEME_SCRIPT } from "./theme";

export const metadata = {
  title: "주가 예측",
  description: "매일의 예측과 그 결과를 확인하는 화면",
  robots: { index: false, follow: false } // no login yet (user decision 2026-12-24)
};

export default function RootLayout({ children }) {
  return (
    <html lang="ko" suppressHydrationWarning>
      <head><script dangerouslySetInnerHTML={{ __html: THEME_SCRIPT }} /></head>
      <body>
        <AppShell stage={stageLabel()}>{children}</AppShell>
      </body>
    </html>
  );
}
