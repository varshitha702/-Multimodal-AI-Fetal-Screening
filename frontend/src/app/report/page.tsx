import type { Metadata } from "next";

import { PageHeader } from "@/components/console";
import { ReportView } from "@/components/report/decision-trace";

export const metadata: Metadata = { title: "Health summary | CarmentaAI" };

export default function ReportPage() {
  return (
    <>
      <PageHeader code="03" kicker="Fetal health summary" title="Heart first, every reason shown">
        Heart (fetal heart rate, cardiothoracic ratio) → growth (HC centile) → image quality, combined by documented rules
        R1–R9. Inputs not provided are listed as not assessed, never assumed normal.
      </PageHeader>
      <ReportView />
    </>
  );
}
