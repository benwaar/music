; beeper.asm — Engine 3: Noise & SFX combined demo
;
; Plays a pattern of noise drum hits and sweep effects from a table.
; Demonstrates all Engine 3 techniques in one sequence:
;   - PRNG noise at different pitches (hi-hat, snare, kick)
;   - Rising sweep (laser)
;   - Falling sweep (explosion)
;   - Timed gaps between sounds
;
; Pattern table format: 3 bytes per entry (type, param1, param2).
;   type 0x01 = noise drum:  param1 = pitch delay, param2 = burst length
;   type 0x02 = sweep up:    param1 = start period, param2 = inner wait
;   type 0x03 = sweep down:  param1 = start period, param2 = inner wait
;   type 0x00 = gap:          param1,param2 = duration (16-bit, hi,lo)
;   type 0xFF = sentinel (end of pattern)
;
; PRNG: "el cheapo" by Shiru — HL += DE, RLC H. Bit 4 of H = speaker.
; Sweep: explicit hi/lo phase with period-proportional wait, DEC/INC C per cycle.

    ORG     0x8000

PRNG_INC    EQU 0x2157

    DI
    LD      IX, PATTERN
    JP      play_pattern

; -------------------------------------------------------------------
; play_pattern — walk the pattern table, dispatch each entry
; -------------------------------------------------------------------
play_pattern:
    LD      A, (IX)
    CP      0xFF
    JR      Z, done

    CP      0x01
    JR      Z, do_noise
    CP      0x02
    JR      Z, do_sweep_up
    CP      0x03
    JR      Z, do_sweep_down
    ; type 0x00 = gap (or any other value = gap)
    JR      do_gap

done:
    JR      $               ; halt

; -------------------------------------------------------------------
; do_noise — PRNG burst drum hit
;   IX+1 = pitch delay, IX+2 = burst length
; -------------------------------------------------------------------
do_noise:
    LD      HL, 0x0001      ; PRNG seed
    LD      DE, PRNG_INC
    LD      B, (IX+2)       ; burst length

noise_loop:
    ADD     HL, DE
    RLC     H

    LD      A, H
    AND     0x10
    ADD     A, 0x01
    OUT     (0xFE), A

    LD      C, (IX+1)       ; pitch delay
pitch_wait:
    DEC     C
    JR      NZ, pitch_wait

    DJNZ    noise_loop

    ; advance to next pattern entry
    INC     IX
    INC     IX
    INC     IX
    JP      play_pattern

; -------------------------------------------------------------------
; do_sweep_up — rising pitch sweep (DEC C each cycle)
;   IX+1 = start period, IX+2 = inner wait
; -------------------------------------------------------------------
do_sweep_up:
    LD      C, (IX+1)       ; start period

sweep_up_loop:
    ; HIGH phase
    LD      A, 0x11
    OUT     (0xFE), A
    LD      B, (IX+2)       ; inner wait
su_hi_w:
    DJNZ    su_hi_w
    LD      B, C
su_hi_c:
    DJNZ    su_hi_c

    ; LOW phase
    LD      A, 0x01
    OUT     (0xFE), A
    LD      B, (IX+2)
su_lo_w:
    DJNZ    su_lo_w
    LD      B, C
su_lo_c:
    DJNZ    su_lo_c

    DEC     C
    JR      NZ, sweep_up_loop

    ; silence after sweep
    XOR     A
    OUT     (0xFE), A

    INC     IX
    INC     IX
    INC     IX
    JP      play_pattern

; -------------------------------------------------------------------
; do_sweep_down — falling pitch sweep (INC C each cycle, until wrap to 0)
;   IX+1 = start period, IX+2 = inner wait
; -------------------------------------------------------------------
do_sweep_down:
    LD      C, (IX+1)       ; start period

sweep_down_loop:
    ; HIGH phase
    LD      A, 0x11
    OUT     (0xFE), A
    LD      B, (IX+2)
sd_hi_w:
    DJNZ    sd_hi_w
    LD      B, C
sd_hi_c:
    DJNZ    sd_hi_c

    ; LOW phase
    LD      A, 0x01
    OUT     (0xFE), A
    LD      B, (IX+2)
sd_lo_w:
    DJNZ    sd_lo_w
    LD      B, C
sd_lo_c:
    DJNZ    sd_lo_c

    INC     C
    JR      NZ, sweep_down_loop

    XOR     A
    OUT     (0xFE), A

    INC     IX
    INC     IX
    INC     IX
    JP      play_pattern

; -------------------------------------------------------------------
; do_gap — timed silence
;   IX+1 = duration high byte, IX+2 = duration low byte
; -------------------------------------------------------------------
do_gap:
    XOR     A
    OUT     (0xFE), A       ; speaker off
    LD      H, (IX+1)
    LD      L, (IX+2)
gap_loop:
    DEC     HL
    LD      A, H
    OR      L
    JR      NZ, gap_loop

    INC     IX
    INC     IX
    INC     IX
    JP      play_pattern

; -------------------------------------------------------------------
; Pattern table
;
; Demo sequence:
;   1. Drum pattern: hi-hat, snare, kick × 2 (with gaps)
;   2. Laser up (rising sweep)
;   3. Gap
;   4. Explosion down (falling sweep)
;
; Noise pitch guide:
;   1 = bright hiss (hi-hat)
;   3 = mid crack (snare)
;   12 = low thud (kick)
;
; Burst length: 80 = standard hit, 40 = short tick, 160 = long rumble
; -------------------------------------------------------------------
PATTERN:
    ; --- Beat 1: hi-hat, snare, kick ---
    DEFB    0x01, 1, 40         ; hi-hat (bright, short)
    DEFB    0x00, 0x10, 0x00    ; gap
    DEFB    0x01, 3, 80         ; snare (mid, standard)
    DEFB    0x00, 0x10, 0x00    ; gap
    DEFB    0x01, 12, 120       ; kick (low, long)
    DEFB    0x00, 0x20, 0x00    ; longer gap

    ; --- Beat 2: same pattern ---
    DEFB    0x01, 1, 40         ; hi-hat
    DEFB    0x00, 0x10, 0x00    ; gap
    DEFB    0x01, 3, 80         ; snare
    DEFB    0x00, 0x10, 0x00    ; gap
    DEFB    0x01, 12, 120       ; kick
    DEFB    0x00, 0x20, 0x00    ; longer gap

    ; --- Laser up ---
    DEFB    0x02, 0xC0, 4       ; sweep up from period 0xC0, inner wait 4
    DEFB    0x00, 0x20, 0x00    ; gap

    ; --- Explosion down ---
    DEFB    0x03, 0x10, 4       ; sweep down from period 0x10, inner wait 4

    DEFB    0xFF                ; end sentinel
