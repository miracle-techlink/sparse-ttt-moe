#!/usr/bin/env python3
"""Extract exactly two public RH20T frames/rows for read-only feedback checks.

Run only on the authorized A100 machine with its RoboInter-Data OSS mount.
This retains raw recorded fields; it does not make a 55-D LingBot mapping,
claim reconstructed delta actions are executed commands, or prove hardware
clock alignment. All generated files go to the supplied isolated output dir.
"""
import argparse
import hashlib
import io
import json
import os
import subprocess
import tarfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def sha(data):
    return hashlib.sha256(data).hexdigest()


def member_bytes(archive, name):
    with tarfile.open(archive, mode='r:') as tar:
        f = tar.extractfile(name)
        if f is None:
            raise FileNotFoundError(name)
        return f.read()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    root = Path('/mnt/oss/liuyue/RoboInter-Data/Annotation_with_action_lerobotv21/lerobot_rh20t_anno')
    episode, first, second = 119, 100, 101
    parquet_archive = root/'data/chunk-000.tar'
    parquet_name = 'chunk-000/episode_000119.parquet'
    raw = member_bytes(parquet_archive, parquet_name)
    columns = ['timestamp', 'frame_index', 'episode_index', 'episode_name', 'camera_view',
               'state', 'action', 'other_information.observation_joint_position']
    table = pq.read_table(pa.BufferReader(raw), columns=columns)
    rows = table.slice(first, 2).to_pylist()
    assert [r['frame_index'] for r in rows] == [first, second]
    assert all(r['episode_index'] == episode for r in rows)
    for row in rows:
        for key in ('state','action','other_information.observation_joint_position'):
            assert np.isfinite(np.asarray(row[key])).all()
    # Inspect source timestamps honestly: dataset README says frame_index / fps,
    # not independently measured camera/controller clock timestamps.
    src = dict(archive=str(parquet_archive), member=parquet_name, member_sha256=sha(raw),
               dataset_info=str(root/'meta/info.json'), source_readme=str(root.parent/'README.md'),
               nominal_hz=10, timestamp_source='frame_index/fps (dataset README)',
               action_semantics='dataset delta EEF; executed command not established',
               target_semantics='recorded next state/joints; physical alignment unverified',
               normalization='raw; no checkpoint 55-D conversion', rows=rows)
    assert 0.099 < rows[1]['timestamp'] - rows[0]['timestamp'] < 0.101
    video_archive = root/'videos/chunk-000.tar'
    video_meta = {}
    for view in ('primary', 'wrist'):
        name = f'chunk-000/observation.images.{view}/episode_000119.mp4'
        video = member_bytes(video_archive, name)
        # A small isolated temporary copy is required because source MP4 may be
        # non-seekable on stdin. Remove exactly this task-owned file afterwards.
        tmp = out/f'.{view}-episode-000119.tmp.mp4'
        if tmp.exists():
            raise FileExistsError(tmp)
        try:
            tmp.write_bytes(video)
            probe = subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
                '-show_entries','stream=codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames',
                '-of','json',str(tmp)], text=True)
            subprocess.run(['ffmpeg','-v','error','-i',str(tmp),'-vf',f'select=between(n\\,{first}\\,{second})',
                '-vsync','0','-start_number',str(first),str(out/f'{view}_%06d.png')], check=True)
        finally:
            tmp.unlink(missing_ok=True)
        files = [out/f'{view}_{i:06d}.png' for i in (first,second)]
        assert all(path.is_file() for path in files)
        video_meta[view] = dict(archive=str(video_archive),member=name,member_sha256=sha(video),
                                stream=json.loads(probe),
                                frames=[dict(file=path.name,sha256=sha(path.read_bytes())) for path in files])
    src['video'] = video_meta
    (out/'sample.json').write_text(json.dumps(src,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(status='ok',output=str(out),episode=episode,frame_indices=[first,second],
                          timestamp_delta=rows[1]['timestamp']-rows[0]['timestamp'],
                          image_files={k:[x['file'] for x in v['frames']] for k,v in video_meta.items()},
                          mapped_55d=False,executed_command_proven=False,hardware_sync_proven=False),indent=2))


if __name__ == '__main__':
    main()
