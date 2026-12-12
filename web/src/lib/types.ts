export type QualityIssue = { code: string; message: string };

export type Quality = {
  ok: boolean;
  blocking: boolean;
  issues: QualityIssue[];
  metrics?: Record<string, number>;
};

export type Prediction = {
  label: string;
  confidence: number;
  probabilities: Record<string, number>;
};

export type NonplasticRoute = {
  label: string;
  recovery_route: string;
  recovery_detail: string;
  recyclable_note: string;
  hazards: string[];
  handling_rules: string[];
  reuse_options: string[];
  regulation_note: string;
  safety_warning: string | null;
};

export type PlasticItem = Prediction & {
  effective_item: string;
  typical_plastic: string;
  bfr_risk: string;
  bfr_note: string;
  hazards: string[];
  handling_rules: string[];
  reuse_options: string[];
  recyclable_note: string;
  regulation_note: string;
};

export type ScanResult =
  | { rejected: true; quality: Quality }
  | {
      rejected: false;
      quality: Quality;
      is_plastic: boolean;
      below_threshold: boolean;
      threshold: number;
      preview: string;
      stage0: Prediction;
      stage1?: PlasticItem;
      route?: NonplasticRoute;
      ms: number;
    };

export type Recycler = {
  id: number;
  name: string;
  address: string;
  state: string;
  pincode: string | null;
  capacity_tpa: number | null;
  lat: number | null;
  lon: number | null;
  location_precision: "pincode" | "locality" | "district" | "state" | null;
};

export type RecyclerData = {
  meta: { source?: string; source_url?: string; as_on?: string; count?: number };
  recyclers: Recycler[];
};

export type OcrResult = {
  success: boolean;
  matched_code: string | null;
  fuzzy_score: number;
  raw_text_matched: string | null;
  preprocessed_preview?: string;
  ocr_findings?: { text: string; confidence: number }[];
  plastic_info?: { notes?: string } | null;
};
