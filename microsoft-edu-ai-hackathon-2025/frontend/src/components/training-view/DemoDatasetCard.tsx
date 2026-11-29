import { useState } from "react";
import { CheckCircle2, FlaskConical, Loader2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { DEMO_DATASETS, loadDemoFiles } from "@/lib/demoDatasets";
import type { DemoDataset, LoadedDemoFiles } from "@/lib/demoDatasets";
import { cls } from "./style";

const TEXT = {
  cs: {
    title: "Vyzkoušejte ukázková data",
    intro: "Načte předpřipravený dataset a vyplní všechny fáze. Pak stačí jen klikat na tlačítka Spustit.",
    load: "Načíst demo",
    loaded: "Demo načteno. Data jsou připravená ve fázích 1, 2, 4 a 5.",
    failed: "Ukázková data se nepodařilo načíst",
    source: "Zdroj",
    license: "licence",
  },
  en: {
    title: "Try the example data",
    intro: "Loads a ready-made dataset and fills in every phase. Then just press the Start buttons.",
    load: "Load demo",
    loaded: "Demo loaded. Data is ready in phases 1, 2, 4 and 5.",
    failed: "Could not load the example data",
    source: "Source",
    license: "license",
  },
};

export function DemoDatasetCard(props: {
  deluxe: boolean;
  uiLanguage: "cs" | "en";
  disabled?: boolean;
  onLoaded: (demo: DemoDataset, files: LoadedDemoFiles) => void;
}) {
  const { deluxe, uiLanguage, disabled, onLoaded } = props;
  const t = TEXT[uiLanguage];
  const [loadingId, setLoadingId] = useState<string | null>(null);
  const [loadedId, setLoadedId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function handleLoad(demo: DemoDataset) {
    setLoadingId(demo.id);
    setError(null);
    try {
      const files = await loadDemoFiles(demo);
      onLoaded(demo, files);
      setLoadedId(demo.id);
    } catch (e) {
      setError(`${t.failed}: ${e instanceof Error ? e.message : String(e)}`);
    } finally {
      setLoadingId(null);
    }
  }

  return (
    <div
      className={`mb-6 p-4 rounded-xl border ${cls(
        deluxe,
        "bg-blue-50/60 border-blue-200",
        "bg-blue-900/20 border-blue-800/50",
      )}`}
    >
      <div className="flex items-center gap-2 mb-1">
        <FlaskConical className={`h-4 w-4 ${cls(deluxe, "text-blue-600", "text-blue-400")}`} aria-hidden="true" />
        <h3 className={`text-sm font-semibold ${cls(deluxe, "text-slate-900", "text-white")}`}>{t.title}</h3>
      </div>
      <p className={`text-xs mb-3 ${cls(deluxe, "text-slate-600", "text-slate-400")}`}>{t.intro}</p>

      {DEMO_DATASETS.map((demo) => (
        <div
          key={demo.id}
          className={`flex flex-col sm:flex-row sm:items-center gap-3 p-3 rounded-lg border ${cls(
            deluxe,
            "bg-white border-slate-200",
            "bg-slate-900/60 border-slate-700",
          )}`}
        >
          <div className="flex-1 min-w-0">
            <p className={`text-sm font-medium ${cls(deluxe, "text-slate-800", "text-slate-200")}`}>
              {demo.title[uiLanguage]}
            </p>
            <p className={`text-xs mt-0.5 ${cls(deluxe, "text-slate-500", "text-slate-400")}`}>
              {demo.description[uiLanguage]}
            </p>
            <p className={`text-[11px] mt-1 ${cls(deluxe, "text-slate-400", "text-slate-500")}`}>
              {t.source}:{" "}
              <a href={demo.source.url} target="_blank" rel="noreferrer" className="underline hover:text-blue-500">
                {demo.source.label}
              </a>{" "}
              ({t.license} {demo.source.license})
            </p>
          </div>
          <Button
            size="sm"
            onClick={() => handleLoad(demo)}
            disabled={disabled || loadingId !== null}
            className="shrink-0"
          >
            {loadingId === demo.id ? (
              <Loader2 className="mr-2 h-4 w-4 animate-spin" />
            ) : loadedId === demo.id ? (
              <CheckCircle2 className="mr-2 h-4 w-4" />
            ) : (
              <FlaskConical className="mr-2 h-4 w-4" />
            )}
            {t.load}
          </Button>
        </div>
      ))}

      {loadedId && !error && (
        <p className={`mt-2 text-xs font-medium ${cls(deluxe, "text-green-700", "text-green-400")}`} role="status">
          {t.loaded}
        </p>
      )}
      {error && (
        <p className={`mt-2 text-xs font-medium ${cls(deluxe, "text-red-700", "text-red-400")}`} role="alert">
          {error}
        </p>
      )}
    </div>
  );
}
