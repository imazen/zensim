#!/usr/bin/env bash
# Check the serving B map against a reviewed research checkout.
set -euo pipefail

if (( $# < 1 || $# > 2 )) || [[ ${2:-} != "" && ${2:-} != --print ]]; then
    printf 'Usage: %s <zensimx checkout> [--print]\n' "$0" >&2
    exit 2
fi

public_root="$(cd -- "$(dirname -- "$0")/.." && pwd)"
research_root="$(cd -- "$1" && pwd)"
if [[ "$public_root" == "$research_root" ]]; then
    printf 'Use separate serving and research checkouts.\n' >&2
    exit 2
fi

moments=zensim/src/moments2/mod.rs
paths=(
    "$moments"
    zensim/src/moments2/kernels.rs
    zensim/src/diffmap.rs
    zensim/src/metric.rs
    zensim/src/streaming.rs
)

shared_blend() {
    awk '
        /^fn blend_warm_diffmap_scale</ { helpers++; active=1 }
        /^type DiffmapWalkOut / { active=0 }
        /^    let \[blend0, blend1, blend2, blend3\] = dm_cfg.scale_blend;$/ { calls++; active=1 }
        /^    if options.masking_strength.is_none\(\) \{/ { active=0 }
        active { print }
        END { if (helpers != 1 || calls != 1) exit 1 }
    ' "$1"
}

public_blend="$(shared_blend "$public_root/$moments")" || {
    printf 'Cannot locate the shared B blend and its dispatch in zensim.\n' >&2
    exit 1
}
research_blend="$(shared_blend "$research_root/$moments")" || {
    printf 'Cannot locate the shared B blend and its dispatch in zensimx.\n' >&2
    exit 1
}
if ! diff -u --label zensim --label zensimx \
    <(printf '%s\n' "$public_blend") <(printf '%s\n' "$research_blend"); then
    printf 'The shared B blend or dispatch differs. Review and port the delta.\n' >&2
    exit 1
fi

fingerprints() {
    local path serving research
    printf 'path\tzensim_blob\tzensimx_blob\n'
    for path in "${paths[@]}"; do
        serving="$(git hash-object --no-filters -- "$public_root/$path")" || return 1
        research="$(git hash-object --no-filters -- "$research_root/$path")" || return 1
        printf '%s\t%s\t%s\n' "$path" "$serving" "$research"
    done
}
current="$(fingerprints)"
if [[ ${2:-} == --print ]]; then
    printf '%s\n' "$current"
elif ! diff -u "$public_root/docs/b-map-sync.tsv" <(printf '%s\n' "$current"); then
    printf 'B map source changed. Review both sides and rerun pixel and score parity before refreshing the ledger.\n' >&2
    exit 1
else
    printf 'B map blend and all %s reviewed source pairs match.\n' "${#paths[@]}"
fi
