import css from "./EnoStateDeviceEditor.sass?inline"
import {Lifecycle} from "@opendaw/lib-std"
import {createElement} from "@opendaw/lib-jsx"
import {Html} from "@opendaw/lib-dom"
import {DeviceEditor} from "@/ui/devices/DeviceEditor.tsx"
import {MenuItems} from "@/ui/devices/menu-items.ts"
import {
    AutomatableParameterFieldAdapter,
    DeviceHost,
    EnoState,
    EnoStateDeviceBoxAdapter,
    InstrumentFactories
} from "@opendaw/studio-adapters"
import {DevicePeakMeter} from "@/ui/devices/panel/DevicePeakMeter.tsx"
import {RadioGroup} from "@/ui/components/RadioGroup"
import {AutomationControl} from "@/ui/components/AutomationControl"
import {EditWrapper} from "@/ui/wrapper/EditWrapper.ts"
import {StudioService} from "@/service/StudioService"
import {ControlContext, createParameterRow, createParameterStack} from "./NanoDeviceEditor/ParameterControls"

const className = Html.adoptStyleSheet(css, "EnoStateDeviceEditor")

type Construct = {
    lifecycle: Lifecycle
    service: StudioService
    adapter: EnoStateDeviceBoxAdapter
    deviceHost: DeviceHost
}

const ENGINE_TIPS = [
    "Tone: plain square wave",
    "Duty: square with adjustable pulse width",
    "Noise: pitched noise, good for hats and snares",
    "Vibrato: square with LFO pitch wobble"
]
const MODE_TIPS = [
    "In tune: every note plays at its true pitch",
    "Z80 exact: as the ZX Spectrum beeper plays it. Low notes share a pitch"
]
const ENGINE_NAMES = ["Tone", "Duty", "Noise", "Vibrato"]
const MODE_NAMES = ["In tune", "Z80 exact"]
const VOICING_NAMES = ["Poly", "Mono"]
const VOICING_TIPS = ["Poly: every key gets its own voice", "Mono: one voice, last key wins, legato glide"]

const engineIndex = (name: string): number => EnoState.Engines.indexOf(name)
const usesDuty = (engine: number): boolean => engine === engineIndex("Duty")
const usesNoise = (engine: number): boolean => engine === engineIndex("Noise")
const usesLfo = (engine: number): boolean => engine === engineIndex("Vibrato")
const usesMode = (engine: number): boolean => !usesNoise(engine)

type Preset = {
    name: string
    tip: string
    engine: number
    mode: number
    duty: number
    noisePitch: number
    lfoDepth: number
    lfoSpeed: number
}
const PRESETS: ReadonlyArray<Preset> = [
    {
        name: "Lead", tip: "Narrow pulse, bright",
        engine: 1, mode: 0, duty: 0.25, noisePitch: 0.1, lfoDepth: 0.2, lfoSpeed: 0.4
    },
    {
        name: "Bass", tip: "Plain square, in tune",
        engine: 0, mode: 0, duty: 0.5, noisePitch: 0.1, lfoDepth: 0.2, lfoSpeed: 0.4
    },
    {
        name: "Hat", tip: "High noise, for hats",
        engine: 2, mode: 0, duty: 0.5, noisePitch: 0.9, lfoDepth: 0.2, lfoSpeed: 0.4
    }
]

export const EnoStateDeviceEditor = ({lifecycle, service, adapter, deviceHost}: Construct) => {
    const {
        engine, mode, duty, noisePitch, lfoDepth, lfoSpeed, octave, tune,
        attack, decay, sustain, release, voicing, glide
    } = adapter.namedParameter
    const {project} = service
    const {editing, midiLearning, liveStreamReceiver} = project
    const controls: ControlContext = {lifecycle, editing, midiLearning, deviceHost}
    const tracks = deviceHost.audioUnitBoxAdapter().tracks
    const radio = (parameter: AutomatableParameterFieldAdapter<number>,
                   names: ReadonlyArray<string>, tips: ReadonlyArray<string>, group: string) => (
        <AutomationControl lifecycle={lifecycle}
                           editing={editing}
                           midiLearning={midiLearning}
                           tracks={tracks}
                           parameter={parameter}>
            <RadioGroup lifecycle={lifecycle}
                        appearance={{framed: true}}
                        className={group}
                        model={EditWrapper.forAutomatableParameter(editing, parameter)}
                        elements={names.map((name, index) => ({
                            value: index,
                            element: (<span>{name}</span>),
                            tooltip: tips[index]
                        }))}/>
        </AutomationControl>
    )
    const applyPreset = (preset: Preset) => editing.modify(() => {
        engine.setValue(preset.engine)
        mode.setValue(preset.mode)
        duty.setValue(preset.duty)
        noisePitch.setValue(preset.noisePitch)
        lfoDepth.setValue(preset.lfoDepth)
        lfoSpeed.setValue(preset.lfoSpeed)
    })
    const presetStack: HTMLElement = (
        <div className="parameter-stack presets">
            <div className="label">Presets</div>
            <div className="preset-list">
                {PRESETS.map(preset => (
                    <button type="button" title={preset.tip} onclick={() => applyPreset(preset)}>
                        {preset.name}
                    </button>
                ))}
            </div>
        </div>
    ) as HTMLElement
    const modeStack: HTMLElement = (
        <div className="parameter-stack mode">
            <div className="label">Mode</div>
            {radio(mode, MODE_NAMES, MODE_TIPS, "mode-select")}
        </div>
    ) as HTMLElement
    const dutyStack: HTMLElement = createParameterStack(controls, "duty", "Duty", duty) as HTMLElement
    const noiseStack: HTMLElement = createParameterStack(controls, "noise", "Noise", noisePitch) as HTMLElement
    const lfoStack: HTMLElement = createParameterStack(controls, "lfo", "LFO", lfoDepth, lfoSpeed) as HTMLElement
    const refresh = () => {
        const index = engine.getValue()
        modeStack.classList.toggle("inactive", !usesMode(index))
        modeStack.title = usesMode(index) ? "" : "Mode has no effect on Noise"
        dutyStack.classList.toggle("inactive", !usesDuty(index))
        noiseStack.classList.toggle("inactive", !usesNoise(index))
        lfoStack.classList.toggle("inactive", !usesLfo(index))
    }
    lifecycle.own(engine.catchupAndSubscribe(refresh))
    return (
        <DeviceEditor lifecycle={lifecycle}
                      service={service}
                      adapter={adapter}
                      populateMenu={parent => MenuItems.forAudioUnitInput(parent, service, deviceHost)}
                      populateControls={() => (
                          <div className={className}>
                              {presetStack}
                              <div className="parameter-stack engine">
                                  <div className="label">Engine</div>
                                  {radio(engine, ENGINE_NAMES, ENGINE_TIPS, "engine-select")}
                              </div>
                              {modeStack}
                              {dutyStack}
                              {noiseStack}
                              {lfoStack}
                              {createParameterStack(controls, "pitch", "Pitch", octave, tune)}
                              <div className="parameter-stack voice">
                                  <div className="label">Voice</div>
                                  {radio(voicing, VOICING_NAMES, VOICING_TIPS, "voicing-select")}
                                  {createParameterRow(controls, glide, "Glide")}
                              </div>
                              <div className="parameter-stack envelope">
                                  <div className="label">Envelope</div>
                                  {createParameterRow(controls, attack, "Attack")}
                                  {createParameterRow(controls, decay, "Decay")}
                                  {createParameterRow(controls, sustain, "Sustain")}
                                  {createParameterRow(controls, release, "Release")}
                              </div>
                          </div>
                      )}
                      populateMeter={() => (
                          <DevicePeakMeter lifecycle={lifecycle}
                                           receiver={liveStreamReceiver}
                                           address={adapter.address}/>
                      )}
                      icon={InstrumentFactories.EnoState.defaultIcon}/>
    )
}
