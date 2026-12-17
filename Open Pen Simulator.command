#!/bin/zsh
lab_dir=${0:A:h}
hand_env="$lab_dir/.venv"
if [[ ! -x "$hand_env/bin/mjpython" ]]; then
  uv venv --python 3.12 "$hand_env" &&
    uv pip install --python "$hand_env/bin/python" -r "$lab_dir/requirements.txt" || exit 1
fi
exec "$hand_env/bin/mjpython" "$lab_dir/pen_lab.py" --view
