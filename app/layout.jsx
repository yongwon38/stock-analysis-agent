import "./globals.css";

export const metadata = {
  title: "Stock Analysis Agent",
  description: "Market data pipeline dashboard for stock research infrastructure."
};

export default function RootLayout({ children }) {
  return (
    <html lang="ko">
      <body>{children}</body>
    </html>
  );
}

