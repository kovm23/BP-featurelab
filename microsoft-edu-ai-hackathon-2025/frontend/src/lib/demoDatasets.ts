/**
 * Built-in demo datasets.
 *
 * The files live in `public/demo/<id>/` and are served as static assets, so a
 * demo needs no backend changes: the loader fetches them and hands them to the
 * pipeline as ordinary `File` objects, exactly as if the user had picked them
 * from disk.
 */
import type { TargetMode } from "@/lib/api";

export interface DemoDataset {
  id: string;
  title: { cs: string; en: string };
  description: { cs: string; en: string };
  /** Target variable text prefilled in Phase 1. */
  targetVariable: string;
  targetMode: TargetMode;
  files: {
    /** Phase 1: up to 10 sample media (ZIP). */
    discovery: string;
    /** Phase 2: training media (ZIP). */
    train: string;
    /** Phase 2: training labels CSV (filename,label). */
    trainLabels: string;
    /** Phase 4: test media (ZIP). */
    test: string;
    /** Phase 5: test labels CSV used for evaluation. */
    testLabels: string;
  };
  source: { label: string; url: string; license: string };
}

export interface LoadedDemoFiles {
  discovery: File;
  train: File;
  trainLabels: File;
  test: File;
  testLabels: File;
}

const base = `${import.meta.env.BASE_URL}demo/street-view/`;

export const DEMO_DATASETS: DemoDataset[] = [
  {
    id: "street-view",
    title: {
      cs: "Street View: Itálie vs. Japonsko",
      en: "Street View: Italy vs. Japan",
    },
    description: {
      cs: "Klasifikace země podle fotografie z Google Street View. 10 vzorků pro objevování featur, 80 trénovacích a 20 testovacích obrázků (2 třídy, vyvážené).",
      en: "Classify the country from a Google Street View photo. 10 samples for feature discovery, 80 training and 20 test images (2 balanced classes).",
    },
    targetVariable: "country where the Street View photo was taken (IT = Italy, JP = Japan)",
    targetMode: "classification",
    files: {
      discovery: `${base}discover.zip`,
      train: `${base}train.zip`,
      trainLabels: `${base}train_labels.csv`,
      test: `${base}test.zip`,
      testLabels: `${base}test_labels.csv`,
    },
    source: {
      label: "charlottev/google-streetview-images-by-country (Hugging Face), subsample K. Lednická",
      url: "https://huggingface.co/datasets/charlottev/google-streetview-images-by-country",
      license: "MIT",
    },
  },
];

async function fetchAsFile(url: string, signal?: AbortSignal): Promise<File> {
  const res = await fetch(url, { signal });
  if (!res.ok) throw new Error(`HTTP ${res.status} (${url})`);
  const blob = await res.blob();
  const name = url.split("/").pop() || "file";
  const type = name.endsWith(".csv") ? "text/csv" : name.endsWith(".zip") ? "application/zip" : blob.type;
  return new File([blob], name, { type });
}

export async function loadDemoFiles(demo: DemoDataset, signal?: AbortSignal): Promise<LoadedDemoFiles> {
  const [discovery, train, trainLabels, test, testLabels] = await Promise.all([
    fetchAsFile(demo.files.discovery, signal),
    fetchAsFile(demo.files.train, signal),
    fetchAsFile(demo.files.trainLabels, signal),
    fetchAsFile(demo.files.test, signal),
    fetchAsFile(demo.files.testLabels, signal),
  ]);
  return { discovery, train, trainLabels, test, testLabels };
}
