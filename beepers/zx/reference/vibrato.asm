; vibrato.asm — LFO pitch wobble engine
; Engine 4, Part B: Synthesis & Effects
;
; Algorithm:
;   Play a tone at period E. Every LFO_SPEED half-cycles, alternate adding
;   and subtracting LFO_DEPTH from E (wobbles pitch up/down). Direction is
;   tracked in L (0 = adding, 1 = subtracting).
;
; Key problem: the LFO section clobbers A, but A holds the speaker state for
;   the next XOR toggle. Solution: PUSH AF / POP AF around the LFO math.
;
; Registers:
;   E = current period
;   C = total outer loops remaining
;   D = period countdown within each half-cycle
;   B = half-cycle counter (0 → 256 per outer step)
;   H = LFO step counter (counts down to 0 → direction flip)
;   L = LFO direction: 0 = add depth, 1 = subtract depth
;   A = speaker XOR state (preserved via PUSH/POP across LFO math)

LFO_DEPTH   EQU 4           ; semitone-ish wobble depth
LFO_SPEED   EQU 12          ; groups until direction flip (smaller = faster wobble)
NOTE_LEN    EQU 160         ; total outer loops (note duration)

    ORG     0x8000
    DI

    LD      E, 100          ; base period (A4-ish)
    LD      C, NOTE_LEN
    LD      H, LFO_SPEED    ; groups until next direction flip
    LD      L, 0            ; LFO direction: 0 = adding
    XOR     A               ; A = 0, speaker off

vibrato_loop:
    LD      B, 0            ; 256 half-cycles per outer step

tone_vib:
    LD      D, E            ; reload period for this half-cycle
vib_inner:
    DEC     D               ; 4T
    NOP                     ; 4T
    NOP                     ; 4T
    JR      NZ, vib_inner   ; 12T (taken) / 7T (fall)
    XOR     0x10            ; toggle speaker
    OUT     (0xFE), A       ; drive speaker
    DJNZ    tone_vib        ; 256 half-cycles done

    ; --- LFO step ---
    ; A holds speaker state — save it so LFO math doesn't corrupt it
    PUSH    AF

    DEC     H               ; count down toward direction flip
    JR      NZ, .no_flip

    LD      H, LFO_SPEED    ; reset LFO counter
    LD      A, L
    XOR     1               ; flip direction bit
    LD      L, A

.no_flip:
    BIT     0, L            ; direction flag: 0 = add, 1 = sub
    JR      NZ, .sub_depth

    ; add depth, clamp at 254
    LD      A, E
    ADD     A, LFO_DEPTH
    CP      255
    JR      NC, .clamp_hi
    LD      E, A
    JR      .lfo_done
.clamp_hi:
    LD      E, 254
    JR      .lfo_done

.sub_depth:
    ; subtract depth, clamp at 2
    LD      A, E
    SUB     LFO_DEPTH
    CP      2
    JR      C, .clamp_lo
    LD      E, A
    JR      .lfo_done
.clamp_lo:
    LD      E, 2

.lfo_done:
    POP     AF              ; restore speaker state in A

    DEC     C
    JR      NZ, vibrato_loop

    XOR     A               ; speaker off
    OUT     (0xFE), A
    JR      $               ; halt
