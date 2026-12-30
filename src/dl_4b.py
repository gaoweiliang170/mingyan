from modelscope import snapshot_download
p = snapshot_download('Qwen/Qwen3-4B-Instruct-2507', cache_dir='/root/mingyan/.cache')
print('OK', p, flush=True)
