import type { CameraRig } from './cameraRig';

export type ActiveControlMode = 'free' | 'cruise' | 'vehicle' | 'voyage' | 'flight';

export interface TouchActions {
  onToggleVoyage: () => void;
  onToggleCruise: () => void;
  onToggleVehicle: () => void;
  onToggleVehicleView: () => void;
  onCycleSun: () => void;
  onCycleQuality: () => void;
  onToggleClouds: () => void;
  onToggleHud: () => void;
  onToggleMap: () => void;
}

/**
 * Multi-touch mobile UI controller for iPhone / iPad / Android.
 *
 * Features:
 *  - Independent touch IDs so you can simultaneously move with the left thumbstick,
 *    look/steer by dragging the open canvas, and hold altitude/throttle/jump buttons.
 *  - Context-aware right action buttons (Free-cam / Cruise Flight / Ground Vehicle).
 *  - Compact top glass pill bar for 1-tap access to Auto-Voyage, Cruise, Buggy, Sun, Quality & HUD.
 *  - Zero PointerLock dependency (fully compatible with iOS Safari WebKit).
 */
export class TouchControls {
  readonly root: HTMLDivElement;
  private readonly rig: CameraRig;
  private readonly actions: TouchActions;

  // Top mode pills (highlighted when active)
  private readonly btnVoyage: HTMLButtonElement;
  private readonly btnCruise: HTMLButtonElement;
  private readonly btnVehicle: HTMLButtonElement;
  private readonly btnClouds: HTMLButtonElement;
  private readonly btnHud: HTMLButtonElement;

  // Compact 1-line mobile telemetry pill shown when full #hud is collapsed
  private readonly miniHud: HTMLDivElement;

  // Left virtual analog joystick
  private readonly stickBase: HTMLDivElement;
  private readonly stickKnob: HTMLDivElement;
  private readonly stickLabel: HTMLDivElement;
  private stickTouchId: number | null = null;
  private stickCenterX = 0;
  private stickCenterY = 0;
  private readonly stickMaxR = 44;

  // Open-canvas drag-to-look touch tracker
  private lookTouchId: number | null = null;
  private lookLastX = 0;
  private lookLastY = 0;

  // Right context-aware action clusters
  private readonly clusterFree: HTMLDivElement;
  private readonly clusterCruise: HTMLDivElement;
  private readonly clusterVehicle: HTMLDivElement;
  private readonly btnSpeedMult: HTMLButtonElement;

  private lastMode: ActiveControlMode = 'free';

  constructor(canvasEl: HTMLElement, rig: CameraRig, actions: TouchActions) {
    this.rig = rig;
    this.actions = actions;

    this.root = document.createElement('div');
    this.root.id = 'touch-ui';
    document.body.appendChild(this.root);

    // ---- 1. Compact Mobile Mini-HUD (top-left) ----
    this.miniHud = document.createElement('div');
    this.miniHud.className = 't-minihud';
    this.miniHud.textContent = 'Seamoon';
    this.root.appendChild(this.miniHud);

    // ---- 2. Top Mode Bar (one-tap pills) ----
    const topBar = document.createElement('div');
    topBar.className = 't-topbar';
    this.btnVoyage = this.makeTapBtn('月⇄地球', () => this.actions.onToggleVoyage());
    this.btnCruise = this.makeTapBtn('クルーズ', () => this.actions.onToggleCruise());
    this.btnVehicle = this.makeTapBtn('バギー', () => this.actions.onToggleVehicle());
    const btnSun = this.makeTapBtn('時間', () => this.actions.onCycleSun());
    this.btnClouds = this.makeTapBtn('雲', () => this.actions.onToggleClouds());
    const btnQual = this.makeTapBtn('画質', () => this.actions.onCycleQuality());
    const btnMap = this.makeTapBtn('地図', () => this.actions.onToggleMap());
    this.btnHud = this.makeTapBtn('詳細', () => this.actions.onToggleHud());
    topBar.append(
      this.btnVoyage,
      this.btnCruise,
      this.btnVehicle,
      this.btnClouds,
      btnSun,
      btnQual,
      btnMap,
      this.btnHud,
    );
    this.root.appendChild(topBar);

    // ---- 3. Bottom-Left Analog Virtual Thumbstick ----
    this.stickBase = document.createElement('div');
    this.stickBase.className = 't-stick';
    this.stickKnob = document.createElement('div');
    this.stickKnob.className = 't-stick-knob';
    this.stickLabel = document.createElement('div');
    this.stickLabel.className = 't-stick-label';
    this.stickLabel.textContent = '移動';
    this.stickBase.append(this.stickKnob, this.stickLabel);
    this.root.appendChild(this.stickBase);

    // ---- 4. Bottom-Right Context-Aware Action Pads ----
    const rightWrap = document.createElement('div');
    rightWrap.className = 't-right';

    // 4a. Free-Cam Cluster: Up / Down / Boost / Speed x1-x5
    this.clusterFree = document.createElement('div');
    this.clusterFree.className = 't-cluster';
    const fRow1 = document.createElement('div');
    fRow1.className = 't-row';
    fRow1.append(
      this.makeHoldBtn('▲ 上昇', 'KeyE'),
      this.makeHoldBtn('▼ 下降', 'KeyQ'),
    );
    const fRow2 = document.createElement('div');
    fRow2.className = 't-row';
    this.btnSpeedMult = this.makeTapBtn('倍率 x1', () => {
      const next = (this.rig.speedMultiplier % 5) + 1;
      this.rig.speedMultiplier = next;
      this.btnSpeedMult.textContent = `倍率 x${next}`;
    });
    fRow2.append(
      this.makeHoldBtn('⚡ 加速', 'ShiftLeft', true),
      this.btnSpeedMult,
    );
    this.clusterFree.append(fRow1, fRow2);

    // 4b. Cruise Flight Cluster: Throttle Up / Brake / Afterburner
    this.clusterCruise = document.createElement('div');
    this.clusterCruise.className = 't-cluster';
    this.clusterCruise.style.display = 'none';
    const cRow1 = document.createElement('div');
    cRow1.className = 't-row';
    cRow1.append(
      this.makeHoldBtn('▲ 加速', 'KeyW'),
      this.makeHoldBtn('▼ 減速', 'KeyS'),
    );
    const cRow2 = document.createElement('div');
    cRow2.className = 't-row';
    cRow2.append(
      this.makeHoldBtn('⚡ ブースト', 'ShiftLeft', true),
      this.makeHoldBtn('↑ 上昇', 'KeyE'),
    );
    this.clusterCruise.append(cRow1, cRow2);

    // 4c. Ground Vehicle / Rover Cluster: Gas / Brake / Jump / Camera View
    this.clusterVehicle = document.createElement('div');
    this.clusterVehicle.className = 't-cluster';
    this.clusterVehicle.style.display = 'none';
    const vRow1 = document.createElement('div');
    vRow1.className = 't-row';
    vRow1.append(
      this.makeHoldBtn('▲ 進む', 'KeyW'),
      this.makeHoldBtn('▼ 後退', 'KeyS'),
    );
    const vRow2 = document.createElement('div');
    vRow2.className = 't-row';
    vRow2.append(
      this.makeHoldBtn('⬆ ジャンプ', 'Space', true),
      this.makeTapBtn('📷 視点', () => this.actions.onToggleVehicleView()),
    );
    this.clusterVehicle.append(vRow1, vRow2);

    rightWrap.append(this.clusterFree, this.clusterCruise, this.clusterVehicle);
    this.root.appendChild(rightWrap);

    this.bindJoystick();
    this.bindCanvasLook(canvasEl);
  }

  private makeTapBtn(label: string, onTap: () => void): HTMLButtonElement {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 't-btn';
    b.textContent = label;
    const fire = (e: Event) => {
      e.preventDefault();
      e.stopPropagation();
      onTap();
    };
    b.addEventListener('touchstart', fire, { passive: false });
    b.addEventListener('mousedown', fire);
    return b;
  }

  private makeHoldBtn(label: string, keyCode: string, accent = false): HTMLButtonElement {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = accent ? 't-pad t-accent' : 't-pad';
    b.textContent = label;
    const press = (e: Event) => {
      e.preventDefault();
      e.stopPropagation();
      b.classList.add('pressed');
      this.rig.setVirtualKey(keyCode, true);
    };
    const release = (e: Event) => {
      e.preventDefault();
      e.stopPropagation();
      b.classList.remove('pressed');
      this.rig.setVirtualKey(keyCode, false);
    };
    b.addEventListener('touchstart', press, { passive: false });
    b.addEventListener('touchend', release, { passive: false });
    b.addEventListener('touchcancel', release, { passive: false });
    b.addEventListener('mousedown', press);
    b.addEventListener('mouseup', release);
    b.addEventListener('mouseleave', release);
    return b;
  }

  private bindJoystick(): void {
    const updateStick = (clientX: number, clientY: number) => {
      const dx = clientX - this.stickCenterX;
      const dy = clientY - this.stickCenterY;
      const dist = Math.hypot(dx, dy);
      const r = Math.min(dist, this.stickMaxR);
      const ang = Math.atan2(dy, dx);
      const kx = Math.cos(ang) * r;
      const ky = Math.sin(ang) * r;
      this.stickKnob.style.transform = `translate(${kx.toFixed(1)}px, ${ky.toFixed(1)}px)`;

      const nx = kx / this.stickMaxR;      // -1 left .. +1 right
      const ny = -ky / this.stickMaxR;     // +1 up/forward .. -1 down/back
      const mag = Math.hypot(nx, ny);
      if (mag < 0.12) {
        this.rig.setVirtualStick(0, 0);
      } else {
        this.rig.setVirtualStick(nx, ny);
      }
    };

    const resetStick = () => {
      this.stickTouchId = null;
      this.stickKnob.style.transform = 'translate(0px, 0px)';
      this.stickBase.classList.remove('active');
      this.rig.setVirtualStick(0, 0);
    };

    this.stickBase.addEventListener('touchstart', (e) => {
      e.preventDefault();
      e.stopPropagation();
      if (this.stickTouchId !== null) return;
      const t = e.changedTouches[0];
      if (!t) return;
      this.stickTouchId = t.identifier;
      const rect = this.stickBase.getBoundingClientRect();
      this.stickCenterX = rect.left + rect.width * 0.5;
      this.stickCenterY = rect.top + rect.height * 0.5;
      this.stickBase.classList.add('active');
      updateStick(t.clientX, t.clientY);
    }, { passive: false });

    window.addEventListener('touchmove', (e) => {
      if (this.stickTouchId === null) return;
      for (let i = 0; i < e.changedTouches.length; i++) {
        const t = e.changedTouches[i];
        if (t.identifier === this.stickTouchId) {
          e.preventDefault();
          updateStick(t.clientX, t.clientY);
          break;
        }
      }
    }, { passive: false });

    const onStickEnd = (e: TouchEvent) => {
      if (this.stickTouchId === null) return;
      for (let i = 0; i < e.changedTouches.length; i++) {
        if (e.changedTouches[i].identifier === this.stickTouchId) {
          resetStick();
          break;
        }
      }
    };
    window.addEventListener('touchend', onStickEnd, { passive: false });
    window.addEventListener('touchcancel', onStickEnd, { passive: false });

    // Also allow mouse dragging the virtual joystick when previewing with ?touch=1 on desktop
    let mouseDragging = false;
    this.stickBase.addEventListener('mousedown', (e) => {
      e.preventDefault();
      e.stopPropagation();
      mouseDragging = true;
      const rect = this.stickBase.getBoundingClientRect();
      this.stickCenterX = rect.left + rect.width * 0.5;
      this.stickCenterY = rect.top + rect.height * 0.5;
      this.stickBase.classList.add('active');
      updateStick(e.clientX, e.clientY);
    });
    window.addEventListener('mousemove', (e) => {
      if (!mouseDragging) return;
      updateStick(e.clientX, e.clientY);
    });
    window.addEventListener('mouseup', () => {
      if (!mouseDragging) return;
      mouseDragging = false;
      resetStick();
    });
  }

  private bindCanvasLook(canvasEl: HTMLElement): void {
    canvasEl.addEventListener('touchstart', (e) => {
      e.preventDefault();
      if (this.lookTouchId !== null) return;
      const t = e.changedTouches[0];
      if (!t) return;
      this.lookTouchId = t.identifier;
      this.lookLastX = t.clientX;
      this.lookLastY = t.clientY;
    }, { passive: false });

    canvasEl.addEventListener('touchmove', (e) => {
      if (this.lookTouchId === null) return;
      for (let i = 0; i < e.changedTouches.length; i++) {
        const t = e.changedTouches[i];
        if (t.identifier === this.lookTouchId) {
          e.preventDefault();
          const dx = t.clientX - this.lookLastX;
          const dy = t.clientY - this.lookLastY;
          this.lookLastX = t.clientX;
          this.lookLastY = t.clientY;
          this.rig.addTouchLook(dx, dy);
          break;
        }
      }
    }, { passive: false });

    const endLook = (e: TouchEvent) => {
      if (this.lookTouchId === null) return;
      for (let i = 0; i < e.changedTouches.length; i++) {
        if (e.changedTouches[i].identifier === this.lookTouchId) {
          this.lookTouchId = null;
          break;
        }
      }
    };
    canvasEl.addEventListener('touchend', endLook, { passive: false });
    canvasEl.addEventListener('touchcancel', endLook, { passive: false });
  }

  /** Sync active mode highlights, context buttons, and compact telemetry text. */
  sync(mode: ActiveControlMode, hudVisible: boolean, cloudsOn: boolean, summaryText: string): void {
    this.miniHud.textContent = summaryText;
    this.miniHud.style.display = hudVisible ? 'none' : 'block';
    this.btnHud.classList.toggle('active', hudVisible);
    this.btnClouds.classList.toggle('active', cloudsOn);
    this.btnVoyage.classList.toggle('active', mode === 'voyage');
    this.btnCruise.classList.toggle('active', mode === 'cruise');
    this.btnVehicle.classList.toggle('active', mode === 'vehicle');
    this.btnSpeedMult.textContent = `倍率 x${this.rig.speedMultiplier}`;

    if (mode !== this.lastMode) {
      this.lastMode = mode;
      // Release any virtual hold keys cleanly on mode switch
      for (const k of ['KeyW', 'KeyS', 'KeyQ', 'KeyE', 'Space', 'ShiftLeft']) {
        this.rig.setVirtualKey(k, false);
      }
      this.clusterFree.style.display = mode === 'free' ? 'flex' : 'none';
      this.clusterCruise.style.display = mode === 'cruise' ? 'flex' : 'none';
      this.clusterVehicle.style.display = mode === 'vehicle' ? 'flex' : 'none';
      this.stickBase.style.display = mode === 'voyage' ? 'none' : 'flex';
      this.stickLabel.textContent =
        mode === 'cruise' ? '操縦' : mode === 'vehicle' ? '運転' : '移動';
    }
  }
}
