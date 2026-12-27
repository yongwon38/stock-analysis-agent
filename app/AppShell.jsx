"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import ThemeButton from "./ThemeButton";
import ui from "./ui.module.css";

const TABS = [
  { href: "/", label: "오늘" },
  { href: "/stocks/005930", label: "종목", under: "/stocks" },
  { href: "/record", label: "기록" },
  { href: "/performance", label: "성능" },
  { href: "/portfolio", label: "내 투자" }
];

export default function AppShell({ stage, children }) {
  const path = usePathname();
  const here = (tab) => (tab.href === "/" ? path === "/" : path.startsWith(tab.under || tab.href));
  return (
    <div className={ui.app}>
      <div className={ui.body}>
        <header className={ui.top}>
          <span className={ui.stage}>{stage} · 시험 중인 예측</span>
          <div className={ui.topActions}>
            <ThemeButton />
            <Link className={ui.topLink} href="/status">운영 상태</Link>
          </div>
        </header>
        {children}
      </div>
      <nav className={ui.nav} aria-label="주 메뉴">
        {TABS.map((tab) => (
          <Link key={tab.href} href={tab.href} aria-current={here(tab) ? "page" : undefined}>{tab.label}</Link>
        ))}
      </nav>
    </div>
  );
}
