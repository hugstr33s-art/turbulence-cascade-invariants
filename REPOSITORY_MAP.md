# Repository map

## Current release

The latest repository release is **v0.3.0**. The primary implementation is
[`cascade_sgs.py`](cascade_sgs.py); the release tag describes the complete
research/audit bundle, while the implementation keeps its own version.

## Where to look

| Path | Role |
| --- | --- |
| `cascade_sgs.py` | Primary SGS implementation and verification CLI |
| `audits/` | Reproducible audits and benchmarks |
| `audits/history/` | Chronological Pass 91+ research scripts and result snapshots |
| `audits/senses/` | Versioned operator-sense implementations |
| `audits/legacy/` | Historical Watchmaker v6/v9 audit scripts |
| `docs/release_notes/` | Repository release notes |
| `USER_MANUAL.md` | User and API guide |
| `requirements.txt` | Python dependencies |

## Version cues

- `cascade_sgs.py` identifies the core operator implementation as v0.1.1.
- The latest repository package/research release is v0.3.0.
- Audits named for Astrarium or Watchmaker versions are experiment integrations,
  not new versions of `cascade_sgs.py`.
