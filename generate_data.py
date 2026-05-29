#!/usr/bin/env python
"""
generate_data.py  —  Run ONCE to pre-compute all cluster data.

Pipeline:
  Excel → BOM parse → product categories → L2 norm → PCA 50D → HDBSCAN
  → t-SNE 2D → t-SNE 3D → weight-normalised PCF residuals → parquet + JSON

Usage (from cluster_explorer/ folder):
    python generate_data.py

Outputs:
    data/bom_clusters.parquet   – one row per component
    data/cluster_profiles.json  – per-cluster material + stats summary
"""

import json, re, sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.manifold import TSNE
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.preprocessing import normalize

warnings.filterwarnings("ignore")

try:
    import hdbscan
except ImportError:
    sys.exit("ERROR: pip install hdbscan")

# ── Paths ──────────────────────────────────────────────────────────────────────
HERE     = Path(__file__).parent
DATA_DIR = HERE / "data"
DATA_DIR.mkdir(exist_ok=True)

# Notebooks use  ../data/  relative to notebooks/
# cluster_explorer/ is a sibling of notebooks/ → same relative path applies
DATA_PATH = HERE.parent / "data" / "20260310_Terralytiq_Pilot_Data.xlsx"
OUT_FILE  = DATA_DIR / "bom_clusters.parquet"
PROF_FILE = DATA_DIR / "cluster_profiles.json"

# ── Pipeline config (mirrors terralytiq_bom_pca_tsne_clustering.ipynb) ────────
RANDOM_STATE     = 42
N_PCA            = 50
HDBSCAN_CLS      = 20
HDBSCAN_SMP      = 3
HDBSCAN_EPSILON  = 0.1
TSNE_PERP        = 40
TSNE_ITER        = 1000
RESIDUAL_STD_THR = 1.5   # ±1.5σ for high/low carbon flags

# ── Product category rules (from terralytiq_weight_normalized_pcf_screening) ──
PRODUCT_LABEL_RULES = {
    "diagnostic_test_strip": [
        "teststreifen", "test strip", "contour next", "accu-chek", "glucose test",
        "blood glucose", "lancet", "lanzette", "blutzucker",
    ],
    "flow_cytometry_reagent": [
        "apc anti-", "fitc anti-", "pe anti-", "pe/", "bv421", "bv510", "bv605",
        "bv711", "bv650", "brilliant violet", "percp", "pacific blue", "apc/cyanine",
        "pe/cyanine", "apc/fire", "apc streptavidin", "apc annexin", "fitc annexin",
        "alexa fluor", "alexa 488", "alexa 647", "alexa 555", "zombie nir",
        "zombie violet", "zombie aqua", "zombie red", "celltrace",
        "cell proliferation kit", "viability staining", "fixable viability",
        "7-aad", "propidium iodide", "compbead", "microbeads", "counting beads",
        "countbright", "mitosox", "trustain", "trustan", "fc blocker", "fcblock",
    ],
    "assay_or_test_kit": [
        "elisa kit", "detection kit", "assay kit", "test kit", "immunoassay",
        "lateral flow", "rapid test", "uriselect", "chromogenic plate",
        "procartaplex", "apoptosis detection kit", "genotyping kit",
        "cell counting slide", "accustart", "accurun", "celltiter-glo",
        "celltiter glo", "cell viability assay", "nano-glo", "hibit",
        "luminescent cell viability", "nano glo", "cobas", "kit cobas",
        "elisa coating", "qft-plus", "qft plus", "genexpert", "lightmix",
        "platelia", "miseq reagent", "nextera", "illumina dna prep",
        "sars genepert", "sequencing kit", "library prep",
    ],
    "extraction_or_purification_kit": [
        "rna extraction", "dna extraction", "rna isolation", "quickextract",
        "quick-rna", "quick-dna", "zymoclean", "zymo", "rdnase set", "miniprep",
        "midiprep", "maxiprep", "gel dna recovery", "rneasy", "dneasy", "qiamp",
        "zymobiomics microbial",
    ],
    "enzyme_or_master_mix": [
        "master mix", "taqman", "qpcr mix", "pcr mix", "polymerase", "ligase",
        "nuclease", "restriction enzyme", "reverse transcriptase", "rt-pcr",
        "adenylation kit", "ampsolution", "collagenase", "dispase", "elastase",
        "proteinase k", "rnase", "dnase", "high-capacity cdna", "suprase",
        "competent e. coli", "competent cells", "neb 5-alpha", "neb 10",
        "lightcycler", "titanium dna amplification", "dna amplification kit",
    ],
    "nucleic_acid_or_oligo": [
        "primer", " probe ", "oligonucleotide", "oligo ", "sirna", "grna", "mirna",
        "scrna", "plasmid", "vector", "nucleotide", "dntp", "atp disodium",
        "atp magnesium", "adenosine 5", "phosphoramidite", "generuler", "dna ladder",
        "dna marker", "cdna reverse transcription", "geneart", "synthetic gene",
        "gene clone", "clone pmx", "clone pmk",
    ],
    "growth_factor_or_cytokine": [
        "peprotech", "bdnf", "vegf", "tgf-", "bmp-", "interleukin", "interferon",
        "chemokine", "il-1", "il-2", "il-3", "il-4", "il-6", "il-7", "il-10",
        "il-17", "il-34", "nt-3", "ngf", "g-csf", "6ckine", "ccl21", "cxcl",
        "stem cell factor", "epidermal growth factor", "egf human", "egf mouse",
        "r-spondin", "rspondin", "wnt", "anti mullerian", "amh",
    ],
    "protein_or_antibody": [
        "antibody", "anti-", "a-human", "a-rat", "a-mouse", "recombinant human",
        "recombinant mouse", "recombinant murine", "recombinant rat",
        "animal-free recombinant", "bovine serum albumin", "bsa", "serum albumin",
        "goat serum", "horse serum", "donkey serum", "human serum", "igg", "igm",
        "fab fragment", "polyclonal", "monoclonal", "streptavidin", "transferrin",
        "apo-transferrin", "fibronectin", "laminin", "vitronectin", "collagen",
        "poly-l-lysine", "poly l lysine", "polylysine", "protease inhibitor",
        "complete edta-free", "complete mini", "aprotinin", "pepstatin", "aebsf",
        "phospho-", "mapk", "erk1", "phospho p44", "peroxidase-conjugated",
        "hrp substrate", "affinipure",
    ],
    "small_molecule_inhibitor": [
        "inhibitor", "chir99021", "chir ", "a 83-01", "a-83-01", "sb431542",
        "ldn-", "mg132", "tamoxifen", "actinomycin", "antimycin", "ar-c", "atn-",
        "fluorouracil", "dimethindene", "hydroxytamoxifen", "doxycycline", "iptg",
        "thiogalactopyranoside", "n-acetyl", "acetyl-l-cysteine",
        "dibutyryladenosine", "cyclic amp", "glutaraldehyde",
    ],
    "antibiotic_or_antimicrobial": [
        "ampicillin", "amphotericin", "amoxicillin", "apramycin", "chloramphenicol",
        "polymyxin", "gentamicin", "kanamycin", "penicillin", "streptomycin",
        "ciprofloxacin", "tetracycline", "antibiotic antimycotic", "antimycotic",
        "mycozap", "amikacin", "clavulanic acid", "carbenicillin",
    ],
    "cell_culture_reagent": [
        "dulbecco", "dmem", "rpmi", "opti-mem", "aim v", "imdm",
        "minimum essential medium", "mem non-essential", "neaa",
        "non-essential amino", "mccoy", "hbss", "dpbs", "stemflex", "stemcell",
        "airway epithelial", "fetal bovine serum", " fbs", "fetal calf", "trypsin",
        "accutase", "accumax", "l-glutamine", "glutamax", "hepes",
        "b-27 supplement", "b27 supplement", "n-2 supplement", "n2 supplement",
        "its supplement", "insulin-transferrin", "organoid", "3dgro", "matrigel",
        "imatrix", "gelatin solution", "anheftungsfaktoren", "lipofectamine",
        "transfection system", "transfection reagent", "electroporation reagent",
        "neon transfection", "freeze medium", "cryopreservation", "bambanker",
        "einfriermedium", "cell line ", "culture insert", "kultur-insert",
        "histopaque", "percoll", "density gradient medium", "iodixanol",
        "coolcell", "cell freezing", "ultrapure water", "dnase/rnase-free",
        "rnase-free water",
    ],
    "culture_media_or_agar": [
        "agar powder", "agar plate", "columbia agar", "mueller hinton", "blood agar",
        "2xyt medium", "lb-bouillon", "luria", "nutrient broth",
        "trockenkulturmedien", "microbial growth", "bacteriology", "difco",
        " agar,", " agar ",
    ],
    "gel_or_electrophoresis": [
        "tgx gel", "tgx stain-free", "bis-tris gel", "bis-tris plus",
        "tris-tricine", "criterion xt", "accupage", "nupage", "nupag",
        "novex nupag", "bolt bis-tris", "bolt sample", "surepage", "sure page",
        "polyacrylamide", "acrylamide", "agarose cassette", "low melt agarose",
        "adb agarose", "bluepippin", "laemmli", "western blot membrane", "protran",
        "amersham protran", "iblot", "electrophoresis", "tris glycine", "tris/glycine",
    ],
    "stain_or_dye": [
        "dapi", "hoechst", "sybr", "propidium iodide", "coomassie",
        "prestained ladder", "pageruler", "trypan blue", "safranin",
        "crystal violet", "live/dead", "calcein", "westernbright", "supersignal",
        "west femto", "west pico", "hrp substrate", "ecl ", "luminol", "wst-1",
        "resazurin", "alamarblue",
    ],
    "chromatography": [
        "sepharose", "affinity gel", "trap agarose", "chelex resin",
        "ion exchange resin", "size exclusion", "gel filtration",
        "myc-trap", "gfp-trap",
    ],
    "filter_or_membrane": [
        "spin column", "centrifugal filter", "amicon ultra", "amicon",
        "syringe filter", "pvdf", "nitrocellulose", "filter steril", "vivaspin",
        "0.2 um filter", "0.22 um", "0.45 um",
    ],
    "chemical_reagent": [
        "paraformaldehyde", "formaldehyde", "formalin", "hydrochloride", "methanol",
        "ethanol", "isopropanol", "2-propanol", "acetone", "chloroform", "dmso",
        "dimethyl sulfoxide", "tween", "triton", "mercaptoethanol",
        "ammonium persulfate", "ammonium hydroxide", "sodium dodecyl", "acetic acid",
        "formic acid", "trifluoro", "epoxide", "propylene oxide", "sucrose",
        "glucose solution", "d-(+)-glucose", "sodium chloride", "potassium chloride",
        "sodium phosphate", "potassium phosphate", "phosphate dibasic",
        "phosphate monobasic", "sodium azide", "sulfate", " bromide", " iodide",
        "perchlorate", "carbonate", "bicarbonate", "peroxide", "whatman fta",
        "destilliertes wasser", "distilled water",
    ],
    "buffer_or_solution": [
        "pbs ", "10x pbs", "20x pbs", "tris buffer", "tbs ", "10x tbs",
        "lysis buffer", "rbc lysis", "wash buffer", "elution buffer",
        "sample buffer", "loading buffer", "laemmli buffer", "saline solution",
        "ringer", "conditioning solution", "reducing agent", "dpbs,", "hbss,",
    ],
    "gas_or_cylinder": [
        "nitrogen cylinder", "gaspak", "anaerogen", "anaerotest",
        "anaerob entwickler", "argon", "helium", "dry ice", "liquid nitrogen",
    ],
    "plastic_consumable": [
        "pipette tip", "filter tip", "filterspitze", "spitze ", "zentrifugenr",
        "rohre ", "microcentrifuge tube", "reaction tube", "reaktionsgef",
        "safe-lock", "cryovial", "cryo vial", "96 well", "384 well", "24 well",
        "12 well", "6 well", "well plate", "microplate", "culture dish", "petri",
        "reservoir", "disposable reservoir", "serological pipette",
        "serology pipette", "auslaufpipette", "pasteurpipette", "pcr plate",
        "strip tube", "8er deckel", "cell culture flask", "kulturflasche",
        "erlenmeyer", "chamber slide", "glass bottom", "accumax tips",
        "accumax tipps", "art spitzen", "eco racks", "viaflo", "luer",
        "schlauchverbinder", " tips,",
    ],
    "device_or_equipment": [
        "thermal cycler", "t100 thermal", "plate reader", "analyzer",
        "spectrophotometer", "microscope", "vortex", "shaker", "incubator",
        "dispenser", "cell counter", "tc10", "pipetman", "pipettor",
        "moerser", "pistill",
    ],
    "ppe_or_safety": [
        "handschuh", "schutzhandschuh", "nitrile glove", "latex glove", "kimtech",
        "eyewash", "safety glasses", "sterilium", "haendedesinfektionsmittel",
        "lab coat", "schutzg.",
    ],
    "absorbent_or_textile": [
        "zellstoff", "askina", "watte", "cellulose", "cotton wool", "benchkote",
        "nonwoven", "gauze", "wipe ", "haushaltspapier", "waschlappen",
        "mikrofaser", "labormantel", "lab coat",
    ],
    "sealing_film": [
        "qpcr folie", "plate seal", "sealing film", "alumaseal", "aeraseal",
        "abdeckplatte", "heat seal film", "pcr seal", "adhas.",
    ],
    "packaging_or_paper": [
        "karton", "corrugated", "kraft paper", "beutel pcr",
        "vern. beutel", "versandkarton",
    ],
    "waste_or_disposal": [
        "mullsack", "muellsack", "zugband", "waste bag", "biohazard bag",
        "garbage bag",
    ],
}

PRODUCT_DESC_EXTRA = {
    "assay_or_test_kit": [
        "diagnostic test cartridge", "str multiplex", "pcr-based str",
        "quantiferon", "detecting sars", "detecting cmv", "detecting hiv",
        "detecting ebv", "detecting bkv", "detecting chlamydia",
        "detecting cytomegalovirus", "elisa kit for detecting",
    ],
    "extraction_or_purification_kit": [
        "library preparation kit", "library prep kit", "dna library",
        "purifying pcr products", "dna cleanup", "purifying dna fragments",
        "plasmid dna purification", "monarch pcr", "wizard sv",
    ],
    "cell_culture_reagent": [
        "knockout serum", "serum-free formulation",
        "cell culture medium formulated", "nutrient-rich medium for cell",
        "ficoll", "lymphoprep", "keratinocyte",
    ],
    "gel_or_electrophoresis": [
        "western blot", "sds-page electrophoresis",
        "pre-cast polyacrylamide", "protein gel for sds",
    ],
    "chromatography": [
        "histidine-tagged", "his-tag", "histrap",
        "macs separator", "magnetic cell separation", "ls column",
    ],
    "filter_or_membrane": [
        "filter tip, 20", "filter tip, 100", "filter tip, 200",
        "filter tip, 1250", "vacusafe filter",
    ],
    "plastic_consumable": [
        "conical centrifuge tube", "50 ml conical", "15 ml conical",
        "polypropylene tube",
    ],
    "device_or_equipment": [
        "pipetting device", "electroporation device", "vacuum pump",
    ],
    "ppe_or_safety": ["disposable gloves", "purple nitrile"],
    "stain_or_dye": [
        "powerup sybr", "fluorescent dye used in real-time",
    ],
    "chemical_reagent": [
        "amino acid used in electrophoresis",
        "detergent for membrane protein", "gdn detergent",
    ],
    "nucleic_acid_or_oligo": [
        "molecular weight marker", "predesigned sirna", "gene silencing",
    ],
}


# ── Helpers ────────────────────────────────────────────────────────────────────
def _norm(name):
    s = str(name).lower().strip()
    s = re.sub(r"&\w+;", " ", s)
    s = re.sub(r"\(tm\)|\(r\)|®|™", " ", s)
    s = s.replace("?", "u")
    s = re.sub(r" -", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def assign_label(name, desc=""):
    n = _norm(name)
    if n == "agar":
        return "culture_media_or_agar"
    for cat, kws in PRODUCT_LABEL_RULES.items():
        if any(kw in n for kw in kws):
            return cat
    if desc:
        d = _norm(desc)
        for cat, kws in PRODUCT_LABEL_RULES.items():
            if any(kw in d for kw in kws):
                return cat
        for cat, kws in PRODUCT_DESC_EXTRA.items():
            if any(kw in d for kw in kws):
                return cat
    return "other"


def bom_pct_dict(raw):
    try:
        items = json.loads(str(raw))
    except Exception:
        return {}
    if not isinstance(items, list):
        return {}
    agg: dict = {}
    for item in items:
        mat = str(item.get("material", "")).strip().lower()
        pct = item.get("percent", item.get("percentage", item.get("pct", 0)))
        try:
            pct = float(pct or 0)
        except (TypeError, ValueError):
            pct = 0.0
        if mat and pct > 0:
            agg[mat] = agg.get(mat, 0.0) + pct
    return agg


def top_materials_str(d, n=5):
    return "; ".join(
        f"{m} ({v:.0f}%)"
        for m, v in sorted(d.items(), key=lambda x: -x[1])[:n]
    )


def dominant_material(d):
    return max(d, key=d.get) if d else "unknown"


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    if not DATA_PATH.exists():
        sys.exit(
            f"\nData file not found:\n  {DATA_PATH}\n\n"
            "Edit DATA_PATH in generate_data.py to point to your Excel file.\n"
        )

    # ── 1. Load ────────────────────────────────────────────────────────────────
    print("[1/7] Loading Excel...")
    raw = pd.read_excel(DATA_PATH, sheet_name="Results")
    raw.columns = [str(c).strip() for c in raw.columns]
    print(f"      {len(raw)} rows × {raw.shape[1]} cols")

    want = [
        "Component Name", "Component ID", "Tier 1 Supplier Short Name",
        "Product description", "Simplified BOM",
        "Total weight (kg)", "Spend per Unit", "Total Spend",
        "PCF (kgco2e / unit)", "Total PCF (kgCO2e)", "Bestellmenge_Total",
    ]
    df = raw[[c for c in want if c in raw.columns]].copy()

    # ── 2. BOM parse + filter ─────────────────────────────────────────────────
    print("[2/7] BOM parse + product categories...")
    df["bom_dict"] = df["Simplified BOM"].apply(bom_pct_dict)
    df["bom_count"] = df["bom_dict"].apply(len)

    mask = (
        df["PCF (kgco2e / unit)"].notna()
        & df["Total weight (kg)"].notna()
        & (df["PCF (kgco2e / unit)"] > 0)
        & (df["Total weight (kg)"] > 0)
        & (df["bom_count"] > 0)
    )
    df = df.loc[mask].copy().reset_index(drop=True)
    print(f"      Valid rows: {len(df)}")

    df["product_category"] = df.apply(
        lambda r: assign_label(
            r["Component Name"],
            str(r.get("Product description", "") or ""),
        ),
        axis=1,
    )
    cov = (df["product_category"] != "other").mean()
    print(f"      Category coverage: {cov:.1%}")
    print("     ", df["product_category"].value_counts().head(5).to_dict())

    df["top_materials"] = df["bom_dict"].apply(top_materials_str)
    df["dominant_material"] = df["bom_dict"].apply(dominant_material)

    # ── 3. BOM matrix + PCA ────────────────────────────────────────────────────
    print(f"[3/7] BOM matrix -> L2 norm -> PCA {N_PCA}D...")
    all_mats = sorted({m for d in df["bom_dict"] for m in d})
    bom_mat = pd.DataFrame(
        [{m: d.get(m, 0.0) for m in all_mats} for d in df["bom_dict"]],
        index=df.index,
    )
    X = bom_mat.values.astype(float)
    X_l2 = normalize(X, norm="l2")
    pca = PCA(n_components=N_PCA, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_l2)
    ev = pca.explained_variance_ratio_.cumsum()[-1]
    print(f"      Explained variance ({N_PCA}D): {ev:.1%}")

    # ── 4. HDBSCAN ────────────────────────────────────────────────────────────
    print("[4/7] HDBSCAN...")
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=HDBSCAN_CLS,
        min_samples=HDBSCAN_SMP,
        cluster_selection_epsilon=HDBSCAN_EPSILON,
        metric="euclidean",
        cluster_selection_method="eom",
    )
    labels = clusterer.fit_predict(X_pca)
    df["cluster"] = labels
    n_cls = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = int((labels == -1).sum())
    print(f"      Clusters: {n_cls}  |  Noise: {n_noise} ({n_noise/len(labels):.1%})")

    # ── 5. t-SNE 2D ───────────────────────────────────────────────────────────
    print("[5/7] t-SNE 2D...")
    Z2 = TSNE(
        n_components=2, perplexity=TSNE_PERP, random_state=RANDOM_STATE,
        max_iter=TSNE_ITER, learning_rate="auto", init="pca",
    ).fit_transform(X_pca)
    df["tsne2d_x"] = Z2[:, 0]
    df["tsne2d_y"] = Z2[:, 1]
    print("      done.")

    # ── 6. t-SNE 3D ───────────────────────────────────────────────────────────
    print("[6/7] t-SNE 3D...")
    Z3 = TSNE(
        n_components=3, perplexity=TSNE_PERP, random_state=RANDOM_STATE,
        max_iter=TSNE_ITER, learning_rate="auto", init="pca",
    ).fit_transform(X_pca)
    df["tsne3d_x"] = Z3[:, 0]
    df["tsne3d_y"] = Z3[:, 1]
    df["tsne3d_z"] = Z3[:, 2]
    print("      done.")

    # ── 7. Weight-normalised PCF residuals ────────────────────────────────────
    print("[7/7] Weight-normalised PCF residuals...")
    df["log_pcf"] = np.log1p(df["PCF (kgco2e / unit)"])
    df["log_weight"] = np.log1p(df["Total weight (kg)"])
    df["cluster_enc"] = df["cluster"] + 1   # noise -1 → 0

    feats = df[["log_weight", "bom_count", "cluster_enc"]].values
    target = df["log_pcf"].values
    y_hat = cross_val_predict(
        Ridge(alpha=1.0), feats, target,
        cv=KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
    )
    res = target - y_hat
    df["residual_zscore"] = (res - res.mean()) / res.std()
    df["is_high_carbon"] = (df["residual_zscore"] > RESIDUAL_STD_THR).astype(int)
    df["is_low_carbon"] = (df["residual_zscore"] < -RESIDUAL_STD_THR).astype(int)
    n_hi, n_lo = int(df["is_high_carbon"].sum()), int(df["is_low_carbon"].sum())
    print(f"      High-carbon flagged: {n_hi}  |  Low-carbon (best-in-class): {n_lo}")

    # ── Cluster profiles (for detail panel) ───────────────────────────────────
    print("     Building cluster profiles...")
    cluster_ids = sorted(c for c in df["cluster"].unique() if c != -1)
    profiles: dict = {}
    for cid in cluster_ids:
        m = df["cluster"] == cid
        sub_bom = bom_mat.loc[m]
        mean_pct = sub_bom.mean().sort_values(ascending=False)
        top_mats = {
            mat: round(float(pct), 2)
            for mat, pct in mean_pct.head(8).items()
            if pct > 0.5
        }
        pcf_s = df.loc[m, "PCF (kgco2e / unit)"]
        spend_s = df.loc[m, "Spend per Unit"]
        profiles[str(cid)] = {
            "n": int(m.sum()),
            "pcf_mean":   round(float(pcf_s.mean()), 4),
            "pcf_median": round(float(pcf_s.median()), 4),
            "pcf_std":    round(float(pcf_s.std()), 4),
            "pcf_min":    round(float(pcf_s.min()), 4),
            "pcf_max":    round(float(pcf_s.max()), 4),
            "spend_mean": round(float(spend_s.mean()), 2),
            "n_high_carbon": int(df.loc[m, "is_high_carbon"].sum()),
            "n_low_carbon":  int(df.loc[m, "is_low_carbon"].sum()),
            "top_materials": top_mats,
        }

    with open(PROF_FILE, "w", encoding="utf-8") as f:
        json.dump(profiles, f, indent=2, ensure_ascii=False)

    # ── Save parquet ──────────────────────────────────────────────────────────
    out = df.rename(columns={
        "Component Name":             "component_name",
        "Component ID":               "component_id",
        "Tier 1 Supplier Short Name": "supplier",
        "Product description":        "product_description",
        "PCF (kgco2e / unit)":        "pcf_per_unit",
        "Total PCF (kgCO2e)":         "total_pcf_kgco2e",
        "Total weight (kg)":          "total_weight_kg",
        "Spend per Unit":             "spend_per_unit",
        "Total Spend":                "total_spend",
        "Bestellmenge_Total":         "bestellmenge_total",
    })

    save_cols = [
        "component_name", "component_id", "supplier", "product_description",
        "pcf_per_unit", "total_pcf_kgco2e", "total_weight_kg",
        "spend_per_unit", "total_spend", "bestellmenge_total",
        "bom_count", "top_materials", "dominant_material", "product_category",
        "cluster", "residual_zscore", "is_high_carbon", "is_low_carbon",
        "tsne2d_x", "tsne2d_y",
        "tsne3d_x", "tsne3d_y", "tsne3d_z",
    ]
    save_cols = [c for c in save_cols if c in out.columns]
    out[save_cols].to_parquet(OUT_FILE, index=False)

    print(f"\nSaved -> {OUT_FILE}")
    print(f"Saved -> {PROF_FILE}")
    print(f"\nRows: {len(out)}  |  Columns: {len(save_cols)}")
    print(f"Clusters: {n_cls}  |  Noise: {n_noise}  |  High-carbon: {n_hi}")


if __name__ == "__main__":
    main()
