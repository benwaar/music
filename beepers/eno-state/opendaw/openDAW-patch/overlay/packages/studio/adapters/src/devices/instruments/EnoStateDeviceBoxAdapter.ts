import {Option, ParseResult, StringMapping, StringResult, UUID, ValueMapping} from "@opendaw/lib-std"
import {EnoStateDeviceBox} from "@opendaw/studio-boxes"
import {Address, BooleanField, StringField} from "@opendaw/lib-box"
import {DeviceHost, Devices, InstrumentDeviceBoxAdapter} from "../../DeviceAdapter"
import {LabeledAudioOutput} from "../../LabeledAudioOutputsOwner"
import {BoxAdaptersContext} from "../../BoxAdaptersContext"
import {ParameterAdapterSet} from "../../ParameterAdapterSet"
import {TrackType} from "../../timeline/TrackType"
import {AudioUnitBoxAdapter} from "../../audio-unit/AudioUnitBoxAdapter"
import {DeviceManualUrls} from "../../DeviceManualUrls"

export namespace EnoState {
    export const Engines = ["Tone", "Duty", "Noise", "Vibrato"]
    export const Modes = ["In tune", "Z80 exact"]
    export const Voicings = ["Poly", "Mono"]
    const MaxDepthFraction = 0.03
    const SpeedSteps = 499
    const DepthSteps = 20
    export const vibratoCents = (unit: number): number =>
        Math.round(1200.0 * Math.log2(1.0 + MaxDepthFraction * Math.round(unit * DepthSteps) / DepthSteps))
    export const vibratoHz = (unit: number): number => (1 + Math.round(unit * SpeedSteps)) / 50.0
    const fromCents = (cents: number): number =>
        Math.min(1.0, Math.max(0.0, (Math.pow(2.0, cents / 1200.0) - 1.0) / MaxDepthFraction))
    const fromHz = (hz: number): number => Math.min(1.0, Math.max(0.0, (hz * 50.0 - 1.0) / SpeedSteps))
    const parseNumber = (text: string, convert: (value: number) => number): ParseResult<number> => {
        const value = parseFloat(text)
        return Number.isNaN(value) ? {type: "unknown", value: text} : {type: "unitValue", value: convert(value)}
    }
    export const VibratoDepthMapping: StringMapping<number> = {
        y: (text: string): ParseResult<number> => parseNumber(text, fromCents),
        x: (unit: number): StringResult => ({value: String(vibratoCents(unit)), unit: "ct"})
    }
    export const VibratoSpeedMapping: StringMapping<number> = {
        y: (text: string): ParseResult<number> => parseNumber(text, fromHz),
        x: (unit: number): StringResult => ({value: vibratoHz(unit).toFixed(2), unit: "Hz"})
    }
}

export class EnoStateDeviceBoxAdapter implements InstrumentDeviceBoxAdapter {
    readonly type = "instrument"
    readonly accepts = "midi"
    readonly manualUrl = DeviceManualUrls.EnoState

    readonly #context: BoxAdaptersContext
    readonly #box: EnoStateDeviceBox

    readonly #parametric: ParameterAdapterSet
    readonly namedParameter

    constructor(context: BoxAdaptersContext, box: EnoStateDeviceBox) {
        this.#context = context
        this.#box = box
        this.#parametric = new ParameterAdapterSet(this.#context)
        this.namedParameter = this.#wrapParameters(box)
    }

    get box(): EnoStateDeviceBox {return this.#box}
    get uuid(): UUID.Bytes {return this.#box.address.uuid}
    get address(): Address {return this.#box.address}
    get labelField(): StringField {return this.#box.label}
    get iconField(): StringField {return this.#box.icon}
    get defaultTrackType(): TrackType {return TrackType.Notes}
    get enabledField(): BooleanField {return this.#box.enabled}
    get minimizedField(): BooleanField {return this.#box.minimized}
    get acceptsMidiEvents(): boolean {return true}

    deviceHost(): DeviceHost {
        return this.#context.boxAdapters
            .adapterFor(this.#box.host.targetVertex.unwrap("no device-host").box, Devices.isHost)
    }

    audioUnitBoxAdapter(): AudioUnitBoxAdapter {return this.deviceHost().audioUnitBoxAdapter()}

    *labeledAudioOutputs(): Iterable<LabeledAudioOutput> {
        yield {address: this.address, label: this.labelField.getValue(), children: () => Option.None}
    }

    terminate(): void {
        this.#parametric.terminate()
    }

    #wrapParameters(box: EnoStateDeviceBox) {
        const percent = StringMapping.percent({fractionDigits: 0})
        return {
            engine: this.#parametric.createParameter(
                box.engine,
                ValueMapping.linearInteger(0, 3),
                StringMapping.indices("", EnoState.Engines), "Engine"),
            mode: this.#parametric.createParameter(
                box.mode,
                ValueMapping.linearInteger(0, 1),
                StringMapping.indices("", EnoState.Modes), "Mode"),
            duty: this.#parametric.createParameter(
                box.duty, ValueMapping.unipolar(), percent, "Duty"),
            noisePitch: this.#parametric.createParameter(
                box.noisePitch, ValueMapping.unipolar(), percent, "Noise Pitch"),
            lfoDepth: this.#parametric.createParameter(
                box.lfoDepth, ValueMapping.unipolar(), EnoState.VibratoDepthMapping, "LFO Depth"),
            lfoSpeed: this.#parametric.createParameter(
                box.lfoSpeed, ValueMapping.unipolar(), EnoState.VibratoSpeedMapping, "LFO Speed"),
            octave: this.#parametric.createParameter(
                box.octave,
                ValueMapping.linearInteger(-2, 2),
                StringMapping.numeric({unit: "oct"}), "Octave", 0.5),
            tune: this.#parametric.createParameter(
                box.tune,
                ValueMapping.linear(-100.0, +100.0),
                StringMapping.numeric({unit: "ct", fractionDigits: 0}), "Tune", 0.5),
            attack: this.#parametric.createParameter(
                box.attack,
                ValueMapping.exponential(0.001, 5.0),
                StringMapping.numeric({unit: "s", fractionDigits: 3}), "Attack"),
            decay: this.#parametric.createParameter(
                box.decay,
                ValueMapping.exponential(0.001, 5.0),
                StringMapping.numeric({unit: "s", fractionDigits: 3}), "Decay", undefined, 0.1),
            sustain: this.#parametric.createParameter(
                box.sustain,
                ValueMapping.unipolar(),
                StringMapping.percent({fractionDigits: 0}), "Sustain", undefined, 0.5),
            release: this.#parametric.createParameter(
                box.release,
                ValueMapping.exponential(0.001, 5.0),
                StringMapping.numeric({unit: "s", fractionDigits: 3}), "Release"),
            voicing: this.#parametric.createParameter(
                box.voicing,
                ValueMapping.linearInteger(0, 1),
                StringMapping.indices("", EnoState.Voicings), "Voicing"),
            glide: this.#parametric.createParameter(
                box.glide,
                ValueMapping.unipolar(),
                StringMapping.numeric({unit: "s", fractionDigits: 2}), "Glide")
        } as const
    }
}
