# PathoShift-CRC (2026/2) — Triagem Robusta em Patologia Digital

Pipeline de processamento digital de imagens (PDI) clássico e classificação histopatológica para o **PathoShift Mini Challenge (`PathoShift-CRC`)**, disciplina de **Processamento de Imagens (2026/2 — UFRRJ)**, evoluído a partir do repositório da Etapa 1 (`Triagem-Patologia-Digital`, branch `v2-pathoshift-crc`).

- **Grupo:** Rodrigo Motta · Giovane Santos de Lima Bahia · Yago Amaral Souza

---

## 1. Pergunta de Investigação e Resumo dos Resultados

> *"Em um classificador histopatológico clássico fixo (`HSV + LBP + Estatísticas + SVM RBF`), combinar normalização cromática Reinhard com preservação de fundo (`tissue-aware`) e filtragem bilateral preservadora de bordas reduz a queda de F1-macro ($\Delta\text{F1-macro}$) sob perturbações de cor/brilho, ruído gaussiano, desfoque e compressão JPEG em comparação ao baseline sem pré-processamento (`E0`) e ao Reinhard ingênuo da Etapa 1 (`E1`)?"*

Resultados oficiais validados via `node evaluate_pathoshift_crc.mjs` (**seed = `42`**, **100% CPU-only**, zero tuning sobre `robustness.csv`, congelamento criptográfico em [`outputs/freeze_record.json`](outputs/freeze_record.json)):

| Experimento | Pré-processamento (PDI) | Val F1-macro | Rob Acc | **Rob F1-macro** | **Queda $\Delta\text{F1}$ (Val−Rob)** | Inf. Rob (CPU) | Bundle |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`E0`** | Sem PDI (Baseline puro) | 0,9353 | 0,5573 | 0,5648 | +0,3705 | 97,9 s | 1,63 MiB |
| **`E1`** | Reinhard ingênuo (Etapa 1) | 0,9188 | 0,6644 | 0,6636 | +0,2552 | 151,2 s | 1,77 MiB |
| **`E2`** | Reinhard `tissue-aware` | 0,9139 | 0,6982 | 0,6926 | +0,2213 | 129,3 s | 1,79 MiB |
| **`E3`** | Filtro Bilateral leve | 0,9347 | 0,6436 | 0,6727 | +0,2620 | 106,9 s | 1,38 MiB |
| **`E4` (Proposta)** | **Bilateral + Reinhard `tissue-aware`** | **0,9259** | **0,8120** | **0,8123** | **+0,1136** | **142,5 s** | **1,62 MiB** |
| `E4q` *(extra)* | `E4` + 2 features de qualidade | 0,9286 | 0,8116 | 0,8117 | +0,1168 | 160,6 s | 1,63 MiB |
| `E5` *(extra)* | Bilateral + CLAHE ($L^*$) | 0,9339 | 0,8093 | 0,8066 | +0,1273 | 205,5 s | 1,64 MiB |

- **Ganho em robustez (`E4` vs. `E0`):** **+24,75 pontos percentuais** em F1-macro (**622 casos recuperados** vs. 49 regressões); redução de **69,3%** na queda $\Delta\text{F1-macro}$.
- **Relatório completo:** [`report/relatorio_pathoshift_crc.pdf`](report/relatorio_pathoshift_crc.pdf).

---

## 2. Configuração Principal e Ambiente

- **Dataset oficial (`data/pathoshift-crc/`, NÃO incluído no `.zip`):** subconjunto oficial `PathoShift-CRC` derivado de `NCT-CRC-HE-100K-NONORM` (Kather et al., 2018; DOI `10.5281/zenodo.1214456`), com 9 classes (`ADI`, `BACK`, `DEB`, `LYM`, `MUC`, `MUS`, `NORM`, `STR`, `TUM`), `224×224` TIFF RGB (`9.000` treino / `2.250` validação / `2.250` robustez).
- **Configuração congelada da proposta:** [`configs/e4_proposal_full.yaml`](configs/e4_proposal_full.yaml)
  - Denoising: filtro bilateral preservador de bordas (`d=5`, `sigma_color=35`, `sigma_space=35`);
  - Normalização cromática: Reinhard `tissue-aware` em CIELAB `float32` (mediana de 200 tiles válidos de `train.csv` filtrados apenas por pixels `white_ratio < 0.85`, proteção de fundo branco `>= 0.85`, *clamping* de ganho `[0.5, 2.0]`);
  - Features fixas (129 dims): Histograma HSV (`32×3`, espectro completo `[0, 1]`), LBP uniforme (`R=3, P=24`, 26 dims), média/desvio RGB (6 dims) e Entropia de Shannon (1 dim);
  - Classificador fixo: `StandardScaler` + `SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", probability=True, random_state=42)`.
- **Hardware executado:** CPU-only (ARM64 8 núcleos, 11,18 GiB RAM, **sem GPU**). Treinamento completo de `E4`: **36,8 min** (`2.206,8 s`, `38,3 s` no ajuste do SVM; `E0`: **5,9 min**). Inferência da proposta: **139,1 s** (validação) e **142,5 s** (robustez) — muito abaixo do limite de 600 s.
- **Seed global:** `42`.

---

## 3. Instalação e Comandos de Reprodução (Cross-Platform)

### Atalhos rápidos (`run.py` — comandos curtos para uso e defesa)

```bash
python run.py resultados   # Tabela oficial completa (E0..E5 e ΔF1) [~0,5 s]
python run.py avaliar      # Executa o avaliador oficial Node.js nos 2 CSVs [~1 s]
python run.py info         # Exibe arquitetura, hardware e guardrails [~0,5 s]
python run.py testar       # 10 testes (anti-vazamento + leitura 100% cega) [~15 s]
python run.py checar       # Auditoria somente leitura do dataset oficial [~1 s]
python run.py prever       # Inferência cega completa (val + rob) + avaliação [~4,5 min]
```

### Requisitos
- Python 3.11+ (testado em Python 3.14.8, CPU-only; exigido por `scikit-learn==1.9.1`)
- Node.js 18+ (para o avaliador oficial `evaluate_pathoshift_crc.mjs`)

```bash
# 1. Instalar dependências (scikit-learn==1.9.1 fixado para compatibilidade com models/*.joblib)
pip install -r requirements.txt
pip install -e .

# 2. Extrair o pacote oficial PathoShift-CRC em ./data/pathoshift-crc/ (somente leitura)
# Deve conter: NCT-CRC-HE-100K-NONORM/, manifests/{train,validation,robustness,labels}.csv e evaluate_pathoshift_crc.mjs

# 3. Verificar arquitetura, hardware e integridade do pacote (somente leitura)
python -m pathoshift describe
python -m pathoshift verify --dataset-dir ./data/pathoshift-crc

# 4. Rodar suíte automatizada de 10 testes (anti-vazamento + leitura 100% cega + congelamento)
python tests/test_pipeline.py
```

### Reproduzir Inferência Cega com o Modelo Congelado (CPU-only, ~2,3 min/manifesto)

```bash
python -m pathoshift infer --bundle ./models/e4_proposal_full.joblib --manifest ./data/pathoshift-crc/manifests/validation.csv --dataset-dir ./data/pathoshift-crc --output ./outputs/predictions_validation.csv

python -m pathoshift infer --bundle ./models/e4_proposal_full.joblib --manifest ./data/pathoshift-crc/manifests/robustness.csv --dataset-dir ./data/pathoshift-crc --output ./outputs/predictions_robustness.csv --robustness
```

### Validar Métricas com o Avaliador Oficial da Disciplina

```bash
node ./data/pathoshift-crc/evaluate_pathoshift_crc.mjs --manifest ./data/pathoshift-crc/manifests/validation.csv --predictions ./outputs/predictions_validation.csv --output ./outputs/official_metrics_validation.json

node ./data/pathoshift-crc/evaluate_pathoshift_crc.mjs --manifest ./data/pathoshift-crc/manifests/robustness.csv --predictions ./outputs/predictions_robustness.csv --output ./outputs/official_metrics_robustness.json
```

### Treinar Todos os Modelos do Zero e Reexecutar a Ablação (Treino -> Congelamento -> Robustez)

Os comandos abaixo **treinam do zero todos os 7 modelos (`E0`, `E1`, `E2`, `E3`, `E4`, `E4q` e `E5`)** exclusivamente em `train.csv`, salvam os arquivos `.joblib` prontos para inferência em `models/`, congelam os hashes em `outputs/freeze_record.json` e executam a avaliação final em `robustness.csv` (atualizando `outputs/final_evaluation_summary.json` para `python run.py resultados`):

```bash
# 1. EDA somente sobre manifests/train.csv
python scripts/generate_eda.py --dataset-dir ./data/pathoshift-crc --output-dir ./outputs

# 2. Treina todos os 7 modelos (salva models/*.joblib), valida em validation.csv e gera outputs/freeze_record.json
python -m pathoshift compare-val --configs configs/e0_baseline_raw.yaml configs/e1_etapa1_reinhard_naive.yaml configs/e2_ablation_reinhard_tissue.yaml configs/e3_ablation_bilateral.yaml configs/e4_proposal_full.yaml configs/e4q_proposal_quality.yaml configs/e5_ablation_clahe_lab.yaml --baseline e0_baseline_raw --proposal e4_proposal_full --dataset-dir ./data/pathoshift-crc --output-dir ./outputs

# 3. Avaliação final pós-congelamento em robustness.csv (valida hashes SHA-256, gera CSVs finais e gráficos)
python -m pathoshift evaluate-final --frozen ./outputs/freeze_record.json --dataset-dir ./data/pathoshift-crc
```

---

## 4. Garantias Anti-Vazamento e Leitura 100% Cega

1. **Somente leitura no dataset oficial:** nenhum arquivo em `data/pathoshift-crc/` é alterado; perturbações ocorrem estritamente em memória.
2. **Bloqueio de treino:** `load_train_manifest()` recusa `validation.csv` e `robustness.csv` e exige `split == "train"` em todas as linhas.
3. **Pure-Pixel Pipeline:** `load_inference_manifest()` descarta a coluna `label` (o objeto `InferenceRecord` não tem atributo de rótulo); todas as funções de PDI/predição aceitam exclusivamente `np.ndarray` de pixels. O teste `test_blind_inference_invariance` comprova predições **bit a bit idênticas** sob pasta plana anônima, ausência de coluna `label`, `image_id` aleatórios e embaralhamento das linhas.
4. **Zero tuning em robustez:** `outputs/freeze_record.json` registra hashes SHA-256 de todos os YAMLs e bundles antes de qualquer leitura de `robustness.csv`.

---

## 5. Aviso Ético, Clínico e Citação

Este projeto tem caráter estritamente acadêmico e experimental. Como o dataset de origem não fornece identificação por paciente, a divisão por tile não constitui validação clínica; o modelo não substitui avaliação anatomopatológica profissional e não deve ser empregado em decisões médicas reais.

**Referência do dataset:** Kather, J. N.; Halama, N.; Marx, A. (2018). *100,000 histological images of human colorectal cancer and healthy tissue*. Zenodo. https://doi.org/10.5281/zenodo.1214456.
