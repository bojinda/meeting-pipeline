#!/usr/bin/env bash
set -euo pipefail
umask 077

INPUT="$1"
BASE_DIR="$HOME/meeting-pipeline"
CONFIG_FILE="$BASE_DIR/config/.env"
OUT_ROOT="$BASE_DIR/meeting-transcripts"
LOG_ROOT="$BASE_DIR/meeting-summaries"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate whisperx

if [ -f "$CONFIG_FILE" ]; then
  set -a
  source "$CONFIG_FILE"
  set +a
fi

source "$BASE_DIR/bin/with-gpu-lock.sh"

: "${WHISPERX_MODEL:=large-v2}"
: "${WHISPERX_BATCH_SIZE:=4}"
: "${WHISPERX_COMPUTE_TYPE:=float16}"
: "${WHISPERX_DEVICE:=cuda}"
: "${WHISPERX_DEVICE_INDEX:=0}"
: "${WHISPERX_LANGUAGE:=en}"
: "${DELETE_SOURCE_AUDIO_AFTER_TRANSCRIPTION:=0}"

BASE="$(basename "$INPUT" .wav)"
OUTDIR="$OUT_ROOT/$BASE"
TRANSCRIPT_JSON="$OUTDIR/$BASE.json"
mkdir -p "$OUTDIR" "$LOG_ROOT"

LOGFILE="$OUTDIR/whisperx.log"
STATUSFILE="$OUTDIR/status.txt"

{
  echo "Started: $(date -Is)"
  echo "Input: $INPUT"
  echo "Output dir: $OUTDIR"
  echo "Model: $WHISPERX_MODEL"
  echo "Batch size: $WHISPERX_BATCH_SIZE"
  echo "Compute type: $WHISPERX_COMPUTE_TYPE"
  echo "Device: $WHISPERX_DEVICE"
  echo "Device index: $WHISPERX_DEVICE_INDEX"
  echo "Delete source audio after transcription: $DELETE_SOURCE_AUDIO_AFTER_TRANSCRIPTION"
} > "$STATUSFILE"

CMD=(
  whisperx "$INPUT"
  --model "$WHISPERX_MODEL"
  --batch_size "$WHISPERX_BATCH_SIZE"
  --compute_type "$WHISPERX_COMPUTE_TYPE"
  --device "$WHISPERX_DEVICE"
  --device_index "$WHISPERX_DEVICE_INDEX"
  --language "$WHISPERX_LANGUAGE"
  --diarize
  --hf_token "$HF_TOKEN"
  --output_dir "$OUTDIR"
)

if [ -n "${WHISPERX_MIN_SPEAKERS:-}" ]; then
  CMD+=(--min_speakers "$WHISPERX_MIN_SPEAKERS")
fi

if [ -n "${WHISPERX_MAX_SPEAKERS:-}" ]; then
  CMD+=(--max_speakers "$WHISPERX_MAX_SPEAKERS")
fi

SAFE_CMD=("${CMD[@]}")
for i in "${!SAFE_CMD[@]}"; do
  if [ "${SAFE_CMD[$i]}" = "--hf_token" ] && [ $((i+1)) -lt ${#SAFE_CMD[@]} ]; then
    SAFE_CMD[$((i+1))]="[REDACTED]"
  fi
done

{
  printf 'Command: '
  printf '%q ' "${SAFE_CMD[@]}"
  printf '\n\n'
} >> "$STATUSFILE"

if AIHUB_GPU_STAGE_INPUT="$INPUT" AIHUB_GPU_STAGE_SETTINGS_FILE="$CONFIG_FILE" aihub_run_gpu_stage gpu0 "WhisperX (GPU0)" "${CMD[@]}" >"$LOGFILE" 2>&1; then
  {
    echo "Completed: $(date -Is)"
    echo "Success: yes"
  } >> "$STATUSFILE"

  if [ "$DELETE_SOURCE_AUDIO_AFTER_TRANSCRIPTION" = "1" ]; then
    if [ -s "$TRANSCRIPT_JSON" ]; then
      if [ -f "$INPUT" ]; then
        rm -f -- "$INPUT"
        echo "Source audio deleted after transcription: yes" >> "$STATUSFILE"
      else
        echo "Source audio deleted after transcription: source already missing" >> "$STATUSFILE"
      fi
    else
      echo "Source audio deleted after transcription: skipped (no transcript JSON found)" >> "$STATUSFILE"
    fi
  else
    echo "Source audio deleted after transcription: no" >> "$STATUSFILE"
  fi

  if [ ! -s "$TRANSCRIPT_JSON" ]; then
    echo "Chunking: no JSON found" >> "$STATUSFILE"
    exit 1
  fi
  if python "$BASE_DIR/bin/transcript_chunker.py" "$TRANSCRIPT_JSON" \
      --target-words "${TRANSCRIPT_CHUNK_TARGET_WORDS:-1400}" \
      --max-words "${TRANSCRIPT_CHUNK_MAX_WORDS:-2200}" >> "$LOGFILE" 2>&1; then
    echo "Chunking: yes" >> "$STATUSFILE"
  else
    CHUNK_STATUS=$?
    echo "Chunking: failed" >> "$STATUSFILE"
    exit "$CHUNK_STATUS"
  fi

  if [ -s "$OUTDIR/chunks_out/transcript_chunks.jsonl" ]; then
    NOTES_OPTIONS=(--meeting-notes --no-meeting-notes-only)
    if [ -n "${MEETING_NOTES_DUAL_GPU_TARGET:-meeting-dual}" ]; then
      NOTES_OPTIONS+=(--dual-gpu-target "${MEETING_NOTES_DUAL_GPU_TARGET:-meeting-dual}")
    fi
    if MEETING_CONFIG_FILE="$CONFIG_FILE" bash "$BASE_DIR/bin/summarize-existing-meeting.sh" "$OUTDIR" "${NOTES_OPTIONS[@]}" >> "$LOGFILE" 2>&1; then
      SUMMARY_STATUS=0
    else
      SUMMARY_STATUS=$?
    fi
    DRAFT_STATUS="$(grep -E '^\[editorial\] (Draft ready|No usable draft)' "$LOGFILE" | tail -n 1 || true)"
    if [ -n "$DRAFT_STATUS" ]; then
      printf '%s\n' "$DRAFT_STATUS" >> "$STATUSFILE"
    else
      echo "No usable draft; see $LOGFILE" >> "$STATUSFILE"
    fi
    echo "Summary runner exit status: $SUMMARY_STATUS" >> "$STATUSFILE"
    if [ "$SUMMARY_STATUS" != 0 ]; then exit "$SUMMARY_STATUS"; fi
  else
    echo "No usable draft: no transcript chunks found" >> "$STATUSFILE"
    exit 1
  fi

else
  {
    echo "Completed: $(date -Is)"
    echo "Success: no"
    echo "See log: $LOGFILE"
  } >> "$STATUSFILE"
  exit 1
fi
