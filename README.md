# AMI speaker diarization and temporal speech analysis

## 1. Project Overview

I built a pipeline to find who speaks when in a meeting, when speakers talk at the same time, and where there are pauses. I used pretrained pyannote Community-1, which estimates the number of speakers automatically. [Community-1 model card](https://huggingface.co/pyannote/speaker-diarization-community-1)

## 2. Dataset

I used two meetings from the AMI test split. The Mix-Headset recordings combine the participants’ headset channels into one track. I used the FluidInference mirror after an earlier request to the official AMI server returned HTTP 503. The ground truth comes from the pyannote AMI benchmark’s `only_words` RTTMs, based on AMI v1.6.2 manual annotations. This convention excludes separately annotated vocal sounds. AMI releases the recordings and manual annotations under CC BY 4.0. [AMI Corpus and license](https://groups.inf.ed.ac.uk/ami/download/) · [AMI test list](https://raw.githubusercontent.com/pyannote/AMI-diarization-setup/main/lists/test.meetings.txt) · [Audio mirror](https://huggingface.co/datasets/FluidInference/ami-corpus-mirror) · [RTTM benchmark](https://github.com/pyannote/AMI-diarization-setup)

| Session | Recording length | Evaluated time | Reference speakers | Plot window |
| --- | ---: | --- | ---: | --- |
| EN2002a | 2142.709375 s | Full recording (0–2142.709375 s) | 4 | 30–120 s |
| TS3003a | 1505.642625 s | 795–885 s (90 s) | 2 | 795–885 s |

I used the full four-speaker meeting and a continuous excerpt with two annotated speakers to cover both cases required by the assignment. The excerpt also contains pauses and overlapping speech.

## 3. Pipeline Architecture and Methodology

When designing the pipeline architecture, I initially thought about
building a modular pipeline, starting with voice activity detection
(VAD) to distinguish speech from silence, followed by speaker
segmentation, speaker embedding extraction, and agglomerative
clustering.

However, since the task allowed the use of pretrained open-source
models, I decided to use pyannote Community-1. As I had not worked
much with speaker diarization before, I also invested time in
understanding the different diarization approaches and how they work.

### Audio Preparation and Diarization

I started by downloading the audio recordings and checking their
duration, sample rate, and channel count. For the excerpt, I cropped the
audio and reference RTTM to the same sample-aligned interval. I shifted the
reference timestamps so both use a clock starting at zero.

I then loaded the pretrained pyannote Community-1 pipeline from
Hugging Face in `diarization.py`, pinned to revision
`3533c8cf8e369892e6b79ff1bf80f7b0286a54ee`.

The pipeline automatically estimates the number of speakers and
returns the time intervals during which each speaker is active,
including simultaneous speaker activity.

### Timeline Reconstruction

Although pyannote provides speaker intervals, I needed a complete
timeline that explicitly represents single-speaker speech, overlapping
speech, and pauses.

For this reason, I implemented an event-driven sweep-line algorithm
in `timeline.py` to build the complete timeline from pyannote's speaker
intervals.

The algorithm rounds speaker start and end times to the nearest
millisecond and keeps the exact audio endpoint. I used a `Counter` to
track how many intervals are active for each speaker. The count increases
when an interval starts and decreases when it ends. I use the number of
distinct active speakers to label each interval as single-speaker speech,
overlap, or silence, and merge adjacent intervals with the same active
speakers.

I chose the sweep-line algorithm instead of fixed-frame discretization
because a fixed frame grid can introduce additional timing errors and
overestimate or underestimate overlap duration.

### Pause Classification

I kept every silent interval in the timeline and included it in total
silence. Only gaps of at least 0.3 seconds contribute to pause counts and
duration statistics. This keeps very short gaps from counting as
conversational pauses.

I classified a pause as intra-speaker or inter-speaker only when exactly
one speaker is active in each neighboring interval. If the same speaker
resumes, it is an intra-speaker pause. If a different speaker starts, it is
an inter-speaker pause. A qualifying gap at the start or end of the
analyzed audio is a boundary pause. I leave an interior pause
unclassified if either neighboring interval contains overlap.

## 4. Installation and Running the Project

### Quick start with CPU (Windows PowerShell)

Install [Git](https://git-scm.com/downloads) and [64-bit Python 3.12](https://www.python.org/downloads/), then run:

```powershell
git clone https://github.com/Madee7/ami-speaker-diarization-task.git
cd ami-speaker-diarization-task
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If `py` is unavailable on Windows, use `python -m venv .venv` after checking that `python --version` reports 3.12. On Linux x86-64, use `python3.12 -m venv .venv` and `.venv/bin/python` in place of `.\.venv\Scripts\python.exe`.

### Sign in and run on your own WAV

1. Sign in to Hugging Face and accept the access terms on the [Community-1 model page](https://huggingface.co/pyannote/speaker-diarization-community-1).
2. Create a [Hugging Face read token](https://huggingface.co/settings/tokens) and paste it when prompted. Then set `$wav` to the path of your recording and run diarization. The first run downloads the model.

```powershell
.\.venv\Scripts\python.exe -m huggingface_hub.cli.hf auth login
$wav = "C:\path\to\meeting.wav"
.\.venv\Scripts\python.exe -m src.diarization "$wav" --device cpu
```

For `meeting.wav`, the outputs are `outputs/meeting.predicted.rttm` and `outputs/meeting.timeline.json`. Use `--output-dir` to write them elsewhere. If the filename contains spaces, pass a short ID such as `--meeting-id meeting` for the output names. The CLI reads WAVs with SoundFile and can proceed if pyannote warns that its optional TorchCodec/FFmpeg decoder failed to load.

To also score a recording and generate a comparison plot, supply a matching RTTM with `--reference` and use `--plot-duration 60` for a recording that is at least 60 s long. If the RTTM recording ID differs from the WAV stem (after removing `.Mix-Headset`), provide it with `--meeting-id`.

### Optional NVIDIA CUDA 12.6 setup

Use a separate environment with a CUDA 12.6-compatible NVIDIA driver. Both options use PyTorch and TorchAudio 2.8.0 and pyannote.audio 4.0.3. The CPU and CUDA requirements select the matching wheel pair. [PyTorch wheel instructions](https://pytorch.org/get-started/previous-versions/#v280)

```powershell
py -3.12 -m venv .venv-cuda
.\.venv-cuda\Scripts\python.exe -m pip install -r requirements-cu126.txt
.\.venv-cuda\Scripts\python.exe -c "import torch, torchaudio; print(torch.__version__, torchaudio.__version__, torch.cuda.is_available())"
```

When the last value is `True`, use `.\.venv-cuda\Scripts\python.exe` in the sign-in and run commands above, and replace `--device cpu` with `--device cuda`. On Linux, the CUDA interpreter path is `.venv-cuda/bin/python`.

### Download the dataset

Run this block to fetch any missing WAVs and RTTMs.

```powershell
New-Item -ItemType Directory -Force data | Out-Null
$audioBase = 'https://huggingface.co/datasets/FluidInference/ami-corpus-mirror/resolve/main/sdm'
$rttmBase = 'https://raw.githubusercontent.com/pyannote/AMI-diarization-setup/main/only_words/rttms/test'
foreach ($id in @('EN2002a', 'TS3003a')) {
    if (!(Test-Path "data/$id.Mix-Headset.wav")) {
        Invoke-WebRequest -UseBasicParsing "$audioBase/$id.Mix-Headset.wav" -OutFile "data/$id.Mix-Headset.wav"
    }
    if (!(Test-Path "data/$id.rttm")) {
        Invoke-WebRequest -UseBasicParsing "$rttmBase/$id.rttm" -OutFile "data/$id.rttm"
    }
}
```

### Reproduce the two experiments

```powershell
.\.venv\Scripts\python.exe -m src.diarization data/EN2002a.Mix-Headset.wav --reference data/EN2002a.rttm --plot-start 30
.\.venv\Scripts\python.exe -m src.diarization data/TS3003a.Mix-Headset.wav --reference data/TS3003a.rttm --start 795 --end 885
```

## 5. Generated Outputs

The two runs write files under `outputs/` with the prefixes `EN2002a` and `TS3003a.795-885s`.

| File suffix | Contents |
| --- | --- |
| `.predicted.rttm` | Predicted speaker IDs, turn start times, and durations. |
| `.timeline.json` | A continuous timeline covering the analyzed audio. |
| `.metrics.json` | Evaluation scores and conversational statistics. |
| `.comparison.png` | A 90 s ground-truth and prediction plot with overlap and pauses highlighted. |

Each timeline row gives `start_time`, `end_time`, and `duration` in seconds. The `event_type` is `single_speaker`, `overlap`, or `pause`. The `active_speakers` list contains one, multiple, or zero IDs, respectively. `pause_type` is included where applicable (`intra_speaker`, `inter_speaker`, or `boundary`). RTTM and JSON times are relative to the analyzed audio. The plots use the original recording clock.

## 6. Evaluation Methodology

After constructing the complete timeline, I checked how well the model
identifies speakers, detects overlapping speech, and distinguishes speech
from silence.

### Diarization Error Rate (DER)

I used DER to evaluate the overall diarization performance. DER is
calculated using three main error components.

- Missed Speech: when the model fails to detect reference speaker activity.
- False Alarm: when the model predicts more speaker activity than is present.
- Speaker Confusion: when speech is assigned to the wrong speaker.

$$
\mathrm{DER} = \frac{T_{\mathrm{missed}} + T_{\mathrm{false\ alarm}} + T_{\mathrm{confusion}}}{T_{\mathrm{reference}}}
$$

The reference speaker time includes the speaking duration of each
speaker, including simultaneous speech.

Since pyannote generates anonymous speaker IDs, the predicted
speaker IDs are matched one-to-one to the reference IDs to maximize
correctly attributed speaker time.

I used a forgiveness collar of 0.0 seconds because I wanted to
evaluate the predicted boundaries without ignoring errors around
speaker transitions. I also included overlapping speech in the
evaluation because overlap detection is one of the main objectives
of this task.

### Overlap and Speech Activity Detection (SAD)

For overlap detection and SAD, I used 10 ms frames to compare
the predictions with the ground truth at each frame midpoint.

For SAD, a frame is considered positive if at least one speaker
is active. For overlap detection, a frame is considered positive
if at least two different speakers are active.

For both tasks, I calculated precision, recall, and F1-score.

$$
Precision = \frac{TP}{TP + FP}
$$

Precision measures how many of the positive predictions made by
the model are actually correct.

$$
Recall = \frac{TP}{TP + FN}
$$

Recall measures how much of the actual positive activity the
model successfully detects.

$$
F1 = 2 \times \frac{Precision \times Recall}{Precision + Recall}
$$

I used F1-score because it gives a combined measure of precision
and recall, rather than evaluating the model based on only one
of them.

### Conversational Statistics

In addition to the evaluation metrics, I calculated conversational
statistics for both the ground truth and the predicted timeline.

These include speaking duration, speaking share, number of speaker
turns, overlap duration, silence duration, and pause statistics.

The speaking share of each speaker is calculated as:

$$
\text{Speaking share}_i =
\frac{\text{Speaking time}_i}{\text{Total speaker time}} \times 100
$$

During overlapping speech, each active speaker contributes to
the total speaker time.

I calculated these statistics to understand how well the predicted
timeline represents the structure of the original conversation,
rather than relying only on the overall DER score.

## 7. Evaluation Results

Both runs use a 0.0 s DER collar and include overlapping speech in scoring. Runtime is GPU inference time per audio minute from the recorded runs, measured from the model call through CUDA synchronization. It excludes model loading, scoring, and export. [EN2002a metrics](outputs/EN2002a.metrics.json) · [TS3003a metrics](outputs/TS3003a.795-885s.metrics.json)

| Metric | EN2002a (full) | TS3003a (795–885 s) |
| --- | ---: | ---: |
| Reference speakers | 4 | 2 |
| Predicted speakers | 4 | 2 |
| DER | 21.90% | 45.33% |
| Missed speech | 13.39% | 33.89% |
| False alarm | 2.85% | 6.19% |
| Speaker confusion | 5.66% | 5.25% |
| Overlap precision | 0.888 | 0.894 |
| Overlap recall | 0.680 | 0.273 |
| Overlap F1 | 0.770 | 0.418 |
| Speech activity precision | 0.985 | 0.915 |
| Speech activity recall | 0.970 | 0.692 |
| Speech activity F1 | 0.978 | 0.788 |
| Runtime (s/audio min) | 3.53 | 9.04 |

Speaker time and turn counts are summed across speakers. Overlap percentage uses time with any active speech. Pause counts use gaps of at least 0.3 s. The JSONs contain the per-speaker breakdown.

| Conversational statistic | EN2002a ref. | EN2002a pred. | TS3003a ref. | TS3003a pred. |
| --- | ---: | ---: | ---: | ---: |
| Total speaker time (s) | 2530.260 | 2263.750 | 29.990 | 21.683 |
| Total speaker turns | 746 | 1000 | 17 | 19 |
| Overlap duration (s) | 519.580 | 397.705 | 2.160 | 0.658 |
| Overlap events | 377 | 343 | 4 | 3 |
| Overlap percentage | 27.42% | 21.31% | 7.76% | 3.13% |
| Silence duration (s) | 247.809 | 276.664 | 62.170 | 68.975 |
| Pause count | 173 | 192 | 12 | 13 |
| Mean pause (s) | 1.390 | 1.380 | 5.142 | 5.280 |
| Median pause (s) | 1.100 | 1.021 | 3.150 | 4.269 |
| Intra-speaker pauses | 41 | 82 | 6 | 5 |
| Inter-speaker pauses | 130 | 110 | 5 | 7 |

## 8. Results Analysis and Discussion

I evaluated the pipeline on two audio recordings, one full meeting with four speakers and a 90-second excerpt from another meeting containing two speakers. I wanted to see how pyannote Community-1 performs in both scenarios. The model successfully identified the correct number of speakers in both experiments.

The full four-speaker meeting had a DER of 21.90%, while the two-speaker excerpt had a DER of 45.33%. The recordings differ in duration, speech distribution, and the amount of overlap. The excerpt has less reference speaker time, so each missed speaker-second has a larger effect on its DER.

While learning about diarization, I watched Federico Landini's lecture, [Speaker Diarization: From Modular to End-to-End Systems](https://www.youtube.com/watch?v=z0th3zib_5Q), from JSALT 2025. This helped me understand the differences between modular and end-to-end approaches. It would be interesting to compare Community-1 with a modular approach on the same recordings, although this comparison was not performed in the current project.

### Diarization Error Rate

From the results, we can clearly see that missed speech is the largest contributor to DER in both experiments, increasing from 13.39% to 33.89%.

What I found interesting is that the speech activity F1-score in the first recording is 97.8%, which is quite high compared to the overall DER. This can happen because the model correctly detects that speech is present but fails to detect all active speakers during overlapping speech.

For example, if two speakers are talking simultaneously and the model detects only one of them, this is still considered a correct speech activity prediction, but it contributes to missed speech in DER.

Speaker confusion remains relatively similar in both experiments, at 5.66% and 5.25%. This suggests that missed speaker activity, rather than speaker confusion, is the main contributor to the difference in DER between the two recordings.

### Overlap Detection

The overlap precision is relatively high in both experiments, at 88.8% and 89.4%. This means that when the model predicts overlapping speech, most of those predictions are correct.

However, the overlap recall is lower, decreasing from 68.0% in the first recording to 27.3% in the second. This means that the model fails to detect a considerable amount of the actual overlapping speech.

I found that missed overlaps were the main weakness. The overlap F1 score fell from 0.770 to 0.418.

In the TS3003a RTTMs, the reference turn from 803.26 to 808.33 s appears as three short predicted fragments. Near 835–837 s, the reference marks overlap at 835.07–835.66 s and 836.51–837.41 s. The prediction captures only a 0.19 s portion of the second interval. These examples use the original meeting clock.

### Conversational Statistics

When comparing the conversational statistics, I noticed that the model underestimates the total speaker time by approximately 10.5% in the first recording and 27.7% in the second. This is consistent with the missed speech observed in both experiments.

Another interesting observation is that the model predicts 1,000 speaker turns in the first recording, while the ground truth contains only 746. This may indicate temporal fragmentation, where the model splits a continuous speaker turn into multiple shorter turns.

This possibility is also supported by the number of intra-speaker pauses, which increases from 41 in the ground truth to 82 in the prediction. However, the individual intervals would need to be inspected to confirm this explanation.

For overlap duration, the model predicts 397.705 seconds compared to 519.580 seconds in the ground truth. The difference in duration alone does not fully explain the quality of the overlap predictions, because some predicted overlaps may occur at incorrect timestamps. This is why evaluating precision, recall, and F1 alongside conversational statistics is important.

Overall, the pipeline performs well in estimating the number of speakers and detecting speech activity, particularly in the full meeting. However, the results suggest that missed speaker activity, overlapping speech detection, and temporal fragmentation are the main areas that need further investigation.

## 9. Limitations and Future Improvements

One of the main limitations of this project is the number of
recordings used for evaluation. I evaluated one full meeting with
four speakers and a 90-second excerpt with two speakers. Since the
recordings differ in duration and speech distribution, I cannot
conclude that the model generally performs better with a specific
number of speakers.

If I had more time, I would evaluate more recordings with similar
durations and different numbers of speakers to make the comparison
more reliable.

I would also like to implement the modular approach that I initially
considered, using VAD, speaker embeddings, clustering, and overlap
handling. This would allow me to compare both approaches using the
same evaluation pipeline and understand their advantages and
limitations.

Another area for improvement is overlap detection, since the results
show that the model misses a considerable amount of overlapping
speech. I would investigate the missed intervals and test whether
adjusting the segmentation settings or fine-tuning the segmentation
model could improve overlap recall.

The higher number of predicted speaker turns also suggests possible
temporal fragmentation. I would investigate whether merging short
gaps between intervals of the same speaker could reduce this problem
without incorrectly removing actual pauses.

Finally, I would experiment with different pause thresholds instead
of relying only on the selected 0.3-second threshold. I would tune these
settings on the AMI development split and reserve the test split for
final evaluation.

## 10. Hardware and Repository Structure

I tested on Windows 11 with Python 3.12.16, an Intel Core i5-10300H, and a GeForce GTX 1650 (4 GB). The tested environment uses PyTorch 2.8.0 with CUDA 12.6 and pyannote.audio 4.0.3.

```text
src/              pipeline, timeline, evaluation, and plotting code
outputs/          RTTM, JSON, and PNG files for both runs
tests/            lightweight evaluation regression test
requirements*.txt  CPU, CUDA 12.6, and shared dependencies
.gitignore        local data, environments, and other exclusions
README.md         project write-up and run instructions
```

The download commands create `data/` locally. Raw recordings and model weights are excluded from the submission.

Run the regression test with `.\.venv\Scripts\python.exe -m unittest discover -s tests`.
