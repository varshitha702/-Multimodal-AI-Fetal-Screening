import type { Metadata } from "next";

import { PageHeader } from "@/components/console";
import { ScanWorkstation } from "@/components/scan/workstation";

export const metadata: Metadata = { title: "Ultrasound | CarmentaAI" };

export default function ScanPage() {
  return (
    <>
      <PageHeader code="01" kicker="Ultrasound workstation" title="Heart first. Then the head.">
        Drop any fetal ultrasound image: the system first identifies what it shows. A heart view gets the heart and
        thorax segmented and the cardiothoracic ratio; a trans-thalamic head gets HC and its centile; anything else is
        sent back for re-acquisition. Every value comes with its uncertainty.
      </PageHeader>
      <ScanWorkstation />
    </>
  );
}
