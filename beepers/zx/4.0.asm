; beeper.asm — Engine 4: Synthesis & Effects combined demo
;
; Plays a sequence demonstrating all three synthesis techniques:
;   1. Envelope decay — pitch drops each outer step (bell/pluck)
;   2. Vibrato — LFO wobbles pitch up/down (sustained note)
;   3. Accented scale — D major with alternating loud/quiet
;
; All three share the same inner loop (DEC D / NOP / NOP / JR NZ = 24T/tick,
; 256 half-cycles per outer step). They differ only in what happens between
; outer steps: envelope changes the period, vibrato modulates it, accent
; changes the toggle mask.
;
; Pattern table: 4 bytes per entry (type, period, duration, param).
;   type 0x01 = envelope decay:  period = start, duration = decay steps, param = rate (INC E per step)
;   type 0x02 = vibrato:         period = base, duration = outer loops, param = LFO depth
;   type 0x03 = accent loud:     period, duration = outer loops, param = ignored (mask 0x18)
;   type 0x04 = accent quiet:    period, duration = outer loops, param = ignored (mask 0x10)
;   type 0xFF = sentinel

    ORG     0x8000

LFO_SPEED   EQU 12          ; groups per LFO direction flip

    DI
    LD      IX, PATTERN
    JP      play_pattern

; -------------------------------------------------------------------
; play_pattern — dispatch each entry
; -------------------------------------------------------------------
play_pattern:
    LD      A, (IX)
    CP      0xFF
    JR      Z, done

    CP      0x01
    JP      Z, do_envelope
    CP      0x02
    JP      Z, do_vibrato
    CP      0x03
    JP      Z, do_accent_loud
    CP      0x04
    JP      Z, do_accent_quiet
    JR      advance             ; unknown type → skip

done:
    JR      $

; -------------------------------------------------------------------
; advance — move to next pattern entry (4 bytes) and loop
; -------------------------------------------------------------------
advance:
    INC     IX
    INC     IX
    INC     IX
    INC     IX
    JP      play_pattern

; -------------------------------------------------------------------
; do_envelope — pitch decay (INC E each outer step)
;   IX+1 = starting period, IX+2 = decay steps, IX+3 = rate (unused, always 1)
; -------------------------------------------------------------------
do_envelope:
    LD      E, (IX+1)       ; starting period
    LD      C, (IX+2)       ; decay steps
    XOR     A               ; speaker off

env_outer:
    LD      B, 0            ; 256 half-cycles

env_tone:
    LD      D, E
env_inner:
    DEC     D
    NOP
    NOP
    JR      NZ, env_inner
    XOR     0x10            ; toggle speaker (EAR only)
    OUT     (0xFE), A
    DJNZ    env_tone

    INC     E               ; period grows → pitch drops
    DEC     C
    JR      NZ, env_outer

    XOR     A
    OUT     (0xFE), A       ; speaker off
    JR      advance

; -------------------------------------------------------------------
; do_vibrato — LFO pitch wobble
;   IX+1 = base period, IX+2 = duration (outer loops), IX+3 = LFO depth
; -------------------------------------------------------------------
do_vibrato:
    LD      E, (IX+1)       ; base period
    LD      C, (IX+2)       ; duration
    LD      H, LFO_SPEED    ; groups until direction flip
    LD      L, 0            ; direction: 0 = add
    XOR     A               ; speaker off

vib_outer:
    LD      B, 0            ; 256 half-cycles

vib_tone:
    LD      D, E
vib_inner:
    DEC     D
    NOP
    NOP
    JR      NZ, vib_inner
    XOR     0x10
    OUT     (0xFE), A
    DJNZ    vib_tone

    ; LFO step — save speaker state
    PUSH    AF

    DEC     H
    JR      NZ, .vib_no_flip
    LD      H, LFO_SPEED
    LD      A, L
    XOR     1
    LD      L, A
.vib_no_flip:

    BIT     0, L
    JR      NZ, .vib_sub

    ; add depth, clamp at 254
    LD      A, E
    ADD     A, (IX+3)
    CP      255
    JR      NC, .vib_clamp_hi
    LD      E, A
    JR      .vib_done
.vib_clamp_hi:
    LD      E, 254
    JR      .vib_done

.vib_sub:
    LD      A, E
    SUB     (IX+3)
    CP      2
    JR      C, .vib_clamp_lo
    LD      E, A
    JR      .vib_done
.vib_clamp_lo:
    LD      E, 2

.vib_done:
    POP     AF

    DEC     C
    JR      NZ, vib_outer

    XOR     A
    OUT     (0xFE), A
    JP      advance

; -------------------------------------------------------------------
; do_accent_loud — tone with XOR 0x18 (EAR+MIC = loud)
;   IX+1 = period, IX+2 = duration (outer loops)
; -------------------------------------------------------------------
do_accent_loud:
    LD      E, (IX+1)
    LD      C, (IX+2)
    XOR     A

acc_loud_outer:
    LD      B, 0

acc_loud_tone:
    LD      D, E
acc_loud_inner:
    DEC     D
    NOP
    NOP
    JR      NZ, acc_loud_inner
    XOR     0x18            ; loud toggle (EAR + MIC)
    OUT     (0xFE), A
    DJNZ    acc_loud_tone

    DEC     C
    JR      NZ, acc_loud_outer
    JP      advance

; -------------------------------------------------------------------
; do_accent_quiet — tone with XOR 0x10 (EAR only = quiet)
;   IX+1 = period, IX+2 = duration (outer loops)
; -------------------------------------------------------------------
do_accent_quiet:
    LD      E, (IX+1)
    LD      C, (IX+2)
    XOR     A

acc_quiet_outer:
    LD      B, 0

acc_quiet_tone:
    LD      D, E
acc_quiet_inner:
    DEC     D
    NOP
    NOP
    JR      NZ, acc_quiet_inner
    XOR     0x10            ; quiet toggle (EAR only)
    OUT     (0xFE), A
    DJNZ    acc_quiet_tone

    DEC     C
    JR      NZ, acc_quiet_outer
    JP      advance

; -------------------------------------------------------------------
; Pattern table: (type, period, duration, param)
;
; Demo:
;   1. Decay bell from A4 (period 100), 50 steps
;   2. Vibrato sustain at A4, 80 steps, depth 4
;   3. Accented D major scale up and down
; -------------------------------------------------------------------
PATTERN:
    ; --- Envelope decay: bell/pluck (period 100→114, 15 steps ≈ 2.7s) ---
    DEFB    0x01, 100, 15, 1

    ; --- Vibrato: sustained wobble (period 100, 20 steps ≈ 3.6s, depth 4) ---
    DEFB    0x02, 100, 20, 4

    ; --- Accented scale: D major up and down ---
    DEFB    0x03, 248, 1, 0         ; D4  loud
    DEFB    0x04, 221, 1, 0         ; E4  quiet
    DEFB    0x03, 197, 1, 0         ; F#4 loud
    DEFB    0x04, 186, 1, 0         ; G4  quiet
    DEFB    0x03, 166, 1, 0         ; A4  loud
    DEFB    0x04, 148, 1, 0         ; B4  quiet
    DEFB    0x03, 132, 1, 0         ; C#5 loud
    DEFB    0x04, 124, 2, 0         ; D5  quiet (held)
    DEFB    0x03, 124, 1, 0         ; D5  loud
    DEFB    0x04, 132, 1, 0         ; C#5 quiet
    DEFB    0x03, 148, 1, 0         ; B4  loud
    DEFB    0x04, 166, 1, 0         ; A4  quiet
    DEFB    0x03, 186, 1, 0         ; G4  loud
    DEFB    0x04, 197, 1, 0         ; F#4 quiet
    DEFB    0x03, 221, 1, 0         ; E4  loud
    DEFB    0x04, 248, 2, 0         ; D4  quiet (held)

    DEFB    0xFF                    ; sentinel
