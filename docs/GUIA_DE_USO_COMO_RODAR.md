# Guia de Uso e Execução — PathoShift-CRC (2026/2)

Manual prático passo a passo para instalar, testar, reproduzir a inferência cega, rodar o avaliador oficial do professor, reexecutar toda a ablação do zero e gerar o pacote `.zip` / relatório PDF em **Windows, Linux, macOS ou Android (AGY)**.

> **Atalhos rápidos (`run.py` — forma mais fácil de usar):** depois de instalar (Seções 2 e 3), você não precisa digitar comandos longos! Basta rodar:
> - `python run.py resultados` *(~0,5 s — tabela oficial completa)*
> - `python run.py avaliar` *(~1 s — roda o avaliador oficial Node.js nos 2 CSVs)*
> - `python run.py testar` *(~15 s — 10 testes anti-vazamento e leitura 100% cega)*
> - `python run.py checar` *(~1 s — auditoria do dataset oficial)*
> - `python run.py prever` *(~4,5 min — gera os 2 CSVs do zero em CPU e avalia)*
> - `python run.py zip` *(monta e valida o `.zip` final)*

---

## 1. Pré-requisitos

- **Python 3.11 ou superior** (testado em Python 3.14.8 — execução **100% CPU-only**, sem necessidade de GPU; exigido por `scikit-learn==1.9.1`);
- **Node.js 18 ou superior** (exigido pelo avaliador oficial `evaluate_pathoshift_crc.mjs`);
- **Espaço livre em disco:** ~3 GiB (para extrair os 11.250 TIFFs do dataset oficial);
- **Opcional (apenas se quiser recompilar o PDF do relatório):** `typst` (`0.15+`).

Verifique se Python e Node.js estão disponíveis no terminal:
```bash
python --version
node --version
```
*(No Windows, se `python` não existir, use `py -3` no lugar de `python`.)*

---

## 2. Instalação do Projeto

### 2.1 Obter o código
Se estiver clonando do GitHub:
```bash
git clone https://github.com/rodrigomotta01/Triagem-Patologia-Digital.git
cd Triagem-Patologia-Digital
git checkout v2-pathoshift-crc
```
Ou descompacte `PathoShift_CRC_Entrega_Final.zip` e entre na pasta extraída.

### 2.2 Criar ambiente virtual e instalar dependências
```bash
# Linux / macOS:
python -m venv .venv
source .venv/bin/activate

# Windows (PowerShell):
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Instale as dependências e o pacote `pathoshift`:
```bash
pip install -r requirements.txt
pip install -e .
```

> **Importante:** O arquivo `requirements.txt` fixa `scikit-learn==1.9.1` para garantir recarregamento seguro dos modelos já treinados em `models/*.joblib`. Se você usar outra versão do `scikit-learn`, prefira retreinar o modelo com `python -m pathoshift train` (Passo 6).

---

## 3. Onde Colocar o Dataset Oficial (`data/pathoshift-crc/`)

O dataset oficial **não vai no Git nem no `.zip`** (regra do enunciado). Extraia `PathoShift-CRC-images.zip` e copie `evaluate_pathoshift_crc.mjs` do kit oficial para dentro de `data/pathoshift-crc/`, deixando exatamente esta estrutura:

```text
data/pathoshift-crc/
├── evaluate_pathoshift_crc.mjs
├── CITATION.md
├── NCT-CRC-HE-100K-NONORM/
│   ├── ADI/  (1.250 arquivos .tif)
│   ├── BACK/ (1.250 arquivos .tif)
│   ├── DEB/  ...
│   ├── LYM/
│   ├── MUC/
│   ├── MUS/
│   ├── NORM/
│   ├── STR/
│   └── TUM/
└── manifests/
    ├── train.csv        (9.000 linhas)
    ├── validation.csv   (2.250 linhas)
    ├── robustness.csv   (2.250 linhas)
    └── labels.csv       (11.250 linhas)
```

> Nenhum comando do projeto altera qualquer arquivo dentro de `data/pathoshift-crc/` (acesso 100% somente leitura).

---

## 4. Comandos Rápidos de Verificação e Testes

### 4.1 Ver arquitetura e hardware detectado
```bash
python -m pathoshift describe
```

### 4.2 Auditar a integridade do pacote oficial (somente leitura)
```bash
python -m pathoshift verify --dataset-dir ./data/pathoshift-crc
```
Confirma 9.000 treino, 2.250 validação, 2.250 robustez, 11.250 TIFFs `224×224`, 0 corrompidos e 0 sobreposição entre partições. *(Use `--quick` para validar apenas os CSVs sem abrir os 11.250 TIFFs.)*

### 4.3 Rodar a suíte de 10 testes (NÃO precisa do dataset real!)
```bash
python tests/test_pipeline.py
```
Gera um mini-pacote sintético temporário (limpo ao final) e valida:
1. Integridade do formato PathoShift-CRC;
2. Bloqueio anti-vazamento no treino (`train` recusa `validation.csv` e `robustness.csv`);
3. Proteção de fundo branco no `ReinhardNormalizer(tissue_aware=True)`;
4. Correção do canal Hue;
5. Determinismo e modo somente leitura das 4 perturbações;
6. Coerência `predicted_label == argmax(proba)` e `confidence == max(proba)`;
7. **`test_blind_inference_invariance`:** prova de leitura 100% cega (pasta plana anônima, sem coluna `label`, IDs aleatórios e ordem embaralhada $\to$ predições bit a bit idênticas);
8. Independência do classificador quanto ao campo `perturbation`;
9. Contrato CSV oficial e validação pelo `evaluate_pathoshift_crc.mjs`;
10. Bloqueio automático (`FREEZE VIOLATION`) se qualquer YAML/bundle for alterado após `freeze_record.json`.

---

## 5. Reproduzir a Inferência Oficial e Avaliar (Sem Precisar Retreinar — ~5 min total)

Usando o bundle congelado da proposta (`models/e4_proposal_full.joblib`, 1,62 MiB):

### 5.1 Gerar `predictions_validation.csv` (~2 min em CPU)
```bash
python -m pathoshift infer \
  --bundle ./models/e4_proposal_full.joblib \
  --manifest ./data/pathoshift-crc/manifests/validation.csv \
  --dataset-dir ./data/pathoshift-crc \
  --output ./outputs/predictions_validation.csv
```

### 5.2 Gerar `predictions_robustness.csv` (~2,3 min em CPU)
```bash
python -m pathoshift infer \
  --bundle ./models/e4_proposal_full.joblib \
  --manifest ./data/pathoshift-crc/manifests/robustness.csv \
  --dataset-dir ./data/pathoshift-crc \
  --output ./outputs/predictions_robustness.csv \
  --robustness
```

### 5.3 Validar com o Avaliador Oficial do Professor (`evaluate_pathoshift_crc.mjs`)
```bash
node ./data/pathoshift-crc/evaluate_pathoshift_crc.mjs \
  --manifest ./data/pathoshift-crc/manifests/validation.csv \
  --predictions ./outputs/predictions_validation.csv \
  --output ./outputs/official_metrics_validation.json

node ./data/pathoshift-crc/evaluate_pathoshift_crc.mjs \
  --manifest ./data/pathoshift-crc/manifests/robustness.csv \
  --predictions ./outputs/predictions_robustness.csv \
  --output ./outputs/official_metrics_robustness.json
```
**Saída esperada (Proposta `E4`):**
- Validação: `accuracy = 0.9258`, `f1_macro = 0.9259` (`samples = 2250`)
- Robustez: `accuracy = 0.8120`, `f1_macro = 0.8123` (`samples = 2250`)

*(Também pode chamar via wrapper Python: `python -m pathoshift validate-official --manifest ... --predictions ... --output ...`.)*

---

## 6. Como Reexecutar Tudo do Zero (EDA + Treino + Ablação + Robustez)

### 6.1 Gerar EDA e figuras antes/depois (somente `train.csv`)
```bash
python scripts/generate_eda.py --dataset-dir ./data/pathoshift-crc --output-dir ./outputs
```

### 6.2 Treinar um único experimento (ex.: só a proposta `E4`)
```bash
python -m pathoshift train --config configs/e4_proposal_full.yaml --dataset-dir ./data/pathoshift-crc
```

### 6.3 Rodar toda a ablação na validação e gravar `outputs/freeze_record.json`
```bash
python -m pathoshift compare-val \
  --configs configs/e0_baseline_raw.yaml configs/e1_etapa1_reinhard_naive.yaml \
            configs/e2_ablation_reinhard_tissue.yaml configs/e3_ablation_bilateral.yaml \
            configs/e4_proposal_full.yaml configs/e4q_proposal_quality.yaml \
            configs/e5_ablation_clahe_lab.yaml \
  --baseline e0_baseline_raw \
  --proposal e4_proposal_full \
  --dataset-dir ./data/pathoshift-crc \
  --output-dir ./outputs \
  --freeze-output ./outputs/freeze_record.json
```
*(Adicione `--reuse-trained` se os `.joblib` já existirem em `models/`.)*

### 6.4 Rodar avaliação final congelada em `robustness.csv` e gerar todos os gráficos
```bash
python -m pathoshift evaluate-final \
  --frozen ./outputs/freeze_record.json \
  --dataset-dir ./data/pathoshift-crc \
  --output-dir ./outputs
```

---

## 7. Recompilar o Relatório PDF e Gerar o `.zip` de Entrega

### Recompilar o PDF (se editar `report/relatorio_pathoshift_crc.typ`)
```bash
typst compile --root . report/relatorio_pathoshift_crc.typ report/relatorio_pathoshift_crc.pdf
```

### Montar e validar automaticamente o `.zip` final (`< 500 MiB`, sem `data/`)
```bash
python scripts/build_submission_zip.py \
  --repo-dir . \
  --dataset-dir ./data/pathoshift-crc \
  --output-zip ./PathoShift_CRC_Entrega_Final.zip
```

---

## 8. Resolução de Problemas Comuns

| Sintoma / Mensagem | Causa | Como resolver |
| :--- | :--- | :--- |
| `ANTI-LEAKAGE: Treinamento bloqueado...` | Tentou passar `validation.csv` ou `robustness.csv` para `train`. | O treino só aceita `manifests/train.csv` (proteção intencional). |
| `FREEZE VIOLATION: YAML/Bundle foi modificado...` | Algum arquivo foi editado depois de gerar `outputs/freeze_record.json`. | Restaure o arquivo original ou rode `compare-val` novamente (antes de avaliar robustez). |
| `InconsistentVersionWarning` ao carregar `.joblib` | Versão do `scikit-learn` diferente de `1.9.1`. | Instale `scikit-learn==1.9.1` (`pip install -r requirements.txt`) ou retreine com `python -m pathoshift train`. |
| `node: command not found` | Node.js não instalado ou fora do `PATH`. | Instale Node.js 18+ (https://nodejs.org ou `pkg install nodejs` no Android). |
| `ModuleNotFoundError: No module named 'pathoshift'` | Pacote local não instalado em modo editável. | Execute `pip install -e .` na raiz do repositório (ou use `PYTHONPATH=src python -m pathoshift ...`). |
| `Permission denied` ao rodar `./script.py` no Android | Armazenamento compartilhado `/storage/emulated/0` é montado com `noexec`. | Chame sempre via interpretador: `python scripts/...`. |
