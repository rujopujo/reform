export const MATERIAL_NAMES: Record<string, string> = {
  plastic: "Plastic",
  metal: "Metal",
  PCB: "Circuit board",
  glass_screen: "Glass screen",
  battery: "Battery",
  unknown: "Not sure",
};

/** Short code shown in the moulded marking, in the ISO 11469 style. */
export const MATERIAL_CODES: Record<string, string> = {
  plastic: "PLASTIC",
  metal: "METAL",
  PCB: "PCB",
  glass_screen: "GLASS",
  battery: "BATTERY",
  unknown: "?",
};

export const ITEM_NAMES: Record<string, string> = {
  keyboard: "Keyboard",
  mouse: "Mouse",
  printer_casing: "Printer casing",
  tv_panel: "TV or monitor casing",
  remote: "Remote control",
  other_plastic: "Plastic housing",
  unknown: "Plastic housing",
};

export const MATERIAL_NOTES: Record<string, string> = {
  battery: "Tape the terminals and carry it separately. Tell the recycler it is a battery before you go.",
  PCB: "Hand circuit boards over whole. Don't burn or acid-strip them: the solder and coatings are toxic.",
  glass_screen: "Keep screens intact. Older CRT and some LCD panels contain lead or mercury.",
  plastic: "Take out batteries and circuit boards first, then hand over the shell.",
  metal: "Separate metal parts from plastic and circuit boards where you can.",
};

export const pct = (p: number) => `${Math.round(p * 100)}%`;
