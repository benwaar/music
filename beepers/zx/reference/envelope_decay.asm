; envelope_decay.asm — pitch decay engine (bell/pluck character)
; Engine 4, Part A: Synthesis & Effects
;
; Algorithm:
;   Play a tone at base period (E). After every 256 half-cycles (one outer
;   loop pass), INC E — period grows, so pitch drops. Repeat for C outer
;   loops (decay steps). Gives a natural-sounding pluck/bell decay arc.
;
; Registers:
;   E = current period (grows each outer pass)
;   C = outer loop counter (number of decay steps)
;   D = period countdown within each half-cycle
;   B = half-cycle counter (0 → 256 iterations)
;   A = speaker state (XOR toggled each half-cycle)

    ORG     0x8000
    DI

    LD      E, 100          ; starting period (≈3.5 MHz / (2 × 100 × ~40T) ≈ 437 Hz, near A4)
    LD      C, 80           ; 80 decay steps — audible arc from A4 down
    XOR     A               ; A = 0, speaker off

decay_loop:
    LD      B, 0            ; 256 half-cycles per step (B=0 → DJNZ counts 256→0)

tone_loop:
    LD      D, E            ; reload period counter for this half-cycle
inner_loop:
    DEC     D               ; 4T
    NOP                     ; 4T
    NOP                     ; 4T
    JR      NZ, inner_loop  ; 12T (taken) / 7T (fall-through)
    XOR     0x10            ; toggle speaker (EAR only)
    OUT     (0xFE), A       ; drive speaker — 11T
    DJNZ    tone_loop       ; 256 half-cycles

    INC     E               ; period grows → pitch drops
    DEC     C
    JR      NZ, decay_loop

    XOR     A               ; speaker off
    OUT     (0xFE), A
    JR      $               ; halt
