import "../../../app/globals.css";

export const metadata = {
  title: "모델 성능",
  description: "삼성전자 예측 모델의 과거 가상 성능",
  robots: { index: false, follow: false }
};

export default function RootLayout({ children }) {
  return (
    <html lang="ko">
      <body>{children}</body>
    </html>
  );
}
