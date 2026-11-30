#!/bin/bash
# CPU job: Tinker LoRA SFT (guardllm/train_tinker.py). Tinker key from git-ignored .secrets.
# tinker needs Python >= 3.11 (nodes: 3.10) and pulls transformers -> private /tmp venv with a uv-managed Python 3.11 (PYTHONNOUSERSITE).
cd $WORKSPACE && mkdir -p $OUTPUT_DIR/logs && source $WORKSPACE/.secrets/tinker.env
export PYTHONNOUSERSITE=1 UV_CACHE_DIR=/tmp/uvcache UV_PYTHON_INSTALL_DIR=/tmp/uvpy
mkdir -p /tmp/uvwhl && python3 -m pip download -q uv --no-deps -d /tmp/uvwhl 2>&1 | tail -2
python3 -c "import zipfile,glob;zipfile.ZipFile(glob.glob('/tmp/uvwhl/uv-*.whl')[0]).extractall('/tmp/uvx')"
UV=$(find /tmp/uvx -name uv -type f | head -1); chmod +x $UV
$UV venv -q -p 3.11 --python-preference only-managed /tmp/tk && $UV pip install -q -p /tmp/tk/bin/python tinker jinja2 pandas pyarrow 2>&1 | tail -2
/tmp/tk/bin/python -c "import tinker, pandas, sys; print('[env] tinker', tinker.__version__, sys.version.split()[0])" || exit 3
[ "${SMOKE:-0}" = 1 ] && exit 0
/tmp/tk/bin/python guardllm/train_tinker.py $SFT $OUTPUT_DIR --seed ${SEED:-0} ${ARGS:-} 2>&1 | grep --line-buffered -v -i "warn" | tee $OUTPUT_DIR/logs/train.log
[ -s $OUTPUT_DIR/done.json ] || exit 5
