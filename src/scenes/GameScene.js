import Phaser from 'phaser';
import LanderPhysics, { keysToAction, PHYSICS } from '../LanderPhysics.js';

export default class GameScene extends Phaser.Scene {
  constructor() {
    super({ key: 'GameScene' });
    this.physicsSim = null;
    this.aiController = null; // injected optionally { getAction(state) }
    this.humanKeys = { w: false, a: false, d: false };
    this.mode = 'human'; // 'human' | 'ai'
    this.graphics = null;
    this.landerGfx = null;
    this.flameGfx = null;
    this.padGfx = null;
    this.groundGfx = null;
    this.ui = {
      speedText: null,
      fuelText: null,
      statusText: null,
      modeText: null,
    };
    this.lastInfo = null;
    this.autoRestartTimer = null;
  }

  init(data) {
    this.aiController = data?.aiController || null;
    this.mode = this.aiController ? 'ai' : 'human';
  }

  create() {
    const { width, height } = this.scale;
    this.cameras.main.setBackgroundColor('#0a0a12');

    // Starfield (simple)
    this.addStars(120);

    // Ground
    this.groundGfx = this.add.graphics();
    this.drawGround();

    // Landing pad
    this.padGfx = this.add.graphics();

    // Lander drawn with graphics (no sprites)
    this.landerGfx = this.add.graphics();
    this.flameGfx = this.add.graphics();

    // UI texts
    const style = { fontFamily: 'monospace', fontSize: '15px', color: '#a0d8ff' };
    this.ui.speedText = this.add.text(16, 16, '', style);
    this.ui.fuelText = this.add.text(16, 38, '', style);
    this.ui.statusText = this.add.text(width / 2, 80, '', {
      fontFamily: 'monospace', fontSize: '28px', color: '#fff'
    }).setOrigin(0.5);
    this.ui.modeText = this.add.text(width - 16, 16, '', {
      fontFamily: 'monospace', fontSize: '14px', color: '#88ffaa'
    }).setOrigin(1, 0);

    // Keyboard input
    this.keys = this.input.keyboard.addKeys('W,A,S,D,SPACE,R');
    this.input.keyboard.on('keydown-W', () => this.humanKeys.w = true);
    this.input.keyboard.on('keyup-W', () => this.humanKeys.w = false);
    this.input.keyboard.on('keydown-A', () => this.humanKeys.a = true);
    this.input.keyboard.on('keyup-A', () => this.humanKeys.a = false);
    this.input.keyboard.on('keydown-D', () => this.humanKeys.d = true);
    this.input.keyboard.on('keyup-D', () => this.humanKeys.d = false);

    // R to restart
    this.keys.R.on('down', () => this.restart());

    // Space toggles AI if available
    this.keys.SPACE.on('down', () => {
      if (this.aiController) {
        this.setMode(this.mode === 'human' ? 'ai' : 'human');
      }
    });

    // Pointer click on status area restarts
    this.input.on('pointerdown', (p) => {
      if (this.physicsSim && (this.physicsSim.landed || this.physicsSim.crashed)) {
        if (p.y < 140) this.restart();
      }
    });

    this.restart();
  }

  addStars(count) {
    const g = this.add.graphics();
    g.fillStyle(0xffffff, 0.85);
    for (let i = 0; i < count; i++) {
      const x = Math.random() * this.scale.width;
      const y = Math.random() * (this.scale.height * 0.82);
      const s = Math.random() * 1.6 + 0.6;
      g.fillRect(x, y, s, s);
    }
  }

  drawGround() {
    const c = PHYSICS;
    const g = this.groundGfx;
    g.clear();
    g.fillStyle(0x223322, 1);
    g.fillRect(0, c.GROUND_Y, c.WORLD_WIDTH, this.scale.height - c.GROUND_Y);

    // Some crater / hill details (static)
    g.fillStyle(0x1a2a1a, 1);
    g.fillRect(80, c.GROUND_Y - 6, 110, 18);
    g.fillRect(580, c.GROUND_Y - 4, 160, 14);
  }

  drawPad(pad) {
    const g = this.padGfx;
    g.clear();
    const py = pad.y;
    const pw = pad.width;
    // Pad base
    g.fillStyle(0x44cc88, 1);
    g.fillRect(pad.x - pw / 2, py - 3, pw, 6);
    // Legs / markers
    g.fillStyle(0x99ffcc, 1);
    g.fillRect(pad.x - pw / 2 + 4, py - 8, 4, 6);
    g.fillRect(pad.x + pw / 2 - 8, py - 8, 4, 6);
  }

  restart() {
    if (this.autoRestartTimer) {
      this.autoRestartTimer.destroy();
      this.autoRestartTimer = null;
    }

    // Flush last human recording before new session
    if (this._lastHumanAction !== null && this.aiController && typeof this.aiController.recordHumanAction === 'function') {
      this.aiController.recordHumanAction(this._humanStartState, this._lastHumanAction, this._humanHoldCount);
    }

    this.physicsSim = new LanderPhysics();
    this.lastInfo = this.physicsSim.getInfo();

    // Slight random horizontal offset for variety
    this.physicsSim.x = PHYSICS.WORLD_WIDTH * 0.5 + (Math.random() - 0.5) * 180;
    this.physicsSim.vx = (Math.random() - 0.5) * 0.9;

    this.drawPad(this.physicsSim.pad);

    this.ui.statusText.setText('');
    this.ui.statusText.setColor('#ffffff');

    this.mode = this.aiController ? this.mode : 'human';
    this.updateModeLabel();

    // Reset human recording state for new play session
    this._lastHumanAction = null;
    this._humanHoldCount = 0;
    this._humanStartState = null;
  }

  flushHumanRecording() {
    if (this._lastHumanAction !== null && this.aiController && typeof this.aiController.recordHumanAction === 'function') {
      this.aiController.recordHumanAction(this._humanStartState, this._lastHumanAction, this._humanHoldCount);
    }
    this._lastHumanAction = null;
    this._humanHoldCount = 0;
    this._humanStartState = null;
  }

  setAIController(controller) {
    this.aiController = controller;
    // Do not force mode here. Caller (UI) will set mode explicitly.
    // This allows keeping aiController reference while in human mode for recording demos.
  }

  setMode(mode) {
    if (!this.aiController && mode === 'ai') return;
    // Flush any pending human recording when leaving human mode
    if (this.mode === 'human' && this._lastHumanAction !== null && this.aiController && typeof this.aiController.recordHumanAction === 'function') {
      this.aiController.recordHumanAction(this._humanStartState, this._lastHumanAction, this._humanHoldCount);
      this._lastHumanAction = null;
      this._humanHoldCount = 0;
      this._humanStartState = null;
    }
    this.mode = mode;
    this.updateModeLabel();
  }

  updateModeLabel() {
    if (!this.ui.modeText) return;
    const txt = this.mode === 'ai' ? 'AI CONTROL (SPACE to toggle)' : 'HUMAN (WASD)  •  SPACE for AI';
    this.ui.modeText.setText(txt);
  }

  _getActionIndex(actionObj) {
    if (!actionObj) return 0;
    const t = actionObj.thrust ? 1 : 0;
    const l = actionObj.left ? 1 : 0;
    const r = actionObj.right ? 1 : 0;
    if (t && l) return 4;
    if (t && r) return 5;
    if (t) return 1;
    if (l) return 2;
    if (r) return 3;
    return 0;
  }

  update(time, delta) {
    if (!this.physicsSim) return;

    const sim = this.physicsSim;
    const prev = this.lastInfo;

    // Determine action
    let action;
    if (this.mode === 'ai' && this.aiController) {
      try {
        const state = sim.getState();
        const act = this.aiController.getAction(state, sim.getInfo());
        action = act; // can be number or {thrust,left,right}
      } catch (e) {
        // Fallback to noop if AI errors
        action = 0;
      }
    } else {
      action = keysToAction(this.humanKeys);

      // Record human play for imitation learning if AI is recording
      if (this.aiController && this.aiController.isRecordingHuman && typeof this.aiController.recordHumanAction === 'function') {
        const currentActionNum = this._getActionIndex(action);
        const currentState = sim.getState();  // state when this action is decided/applied

        if (this._lastHumanAction !== null) {
          if (currentActionNum === this._lastHumanAction) {
            this._humanHoldCount++;
          } else {
            // Record the previous sustained action
            this.aiController.recordHumanAction(this._humanStartState, this._lastHumanAction, this._humanHoldCount);
            this._humanStartState = currentState;
            this._lastHumanAction = currentActionNum;
            this._humanHoldCount = 1;
          }
        } else {
          this._humanStartState = currentState;
          this._lastHumanAction = currentActionNum;
          this._humanHoldCount = 1;
        }
      }
    }

    // Step simulation
    const info = sim.step(action);
    this.lastInfo = info;

    // Render
    this.renderLander(info);
    this.updateUI(info);

    // Terminal state handling
    if ((info.landed || info.crashed) && !this.autoRestartTimer) {
      this.showTerminalMessage(info);

      // On successful landing while recording human, immediately flush the current
      // human action/hold (the thrust sequence that achieved the landing) so it
      // is saved as a demo for imitation, even before auto-restart or manual stop.
      if (info.landed && this.aiController && this.aiController.isRecordingHuman && typeof this.aiController.recordHumanAction === 'function') {
        this.flushHumanRecording();
        if (typeof this.aiController.stopRecordingHuman === 'function') {
          this.aiController.stopRecordingHuman();
        }
      }

      // Auto-restart after delay (keeps training flow nice too)
      this.autoRestartTimer = this.time.delayedCall(1350, () => {
        if (this.scene.isActive() && this.physicsSim === sim) {
          this.restart();
        }
      });
    }

    // Expose for external observers (AI training hooks)
    if (this.onStep) {
      try { this.onStep(prev, info, action); } catch (_) {}
    }
  }

  renderLander(info) {
    const g = this.landerGfx;
    const f = this.flameGfx;
    g.clear();
    f.clear();

    const { x, y, angle, thrusting } = info;
    const w = PHYSICS.LANDER_WIDTH;
    const h = PHYSICS.LANDER_HEIGHT;

    // Body (triangle-ish lander)
    g.save();
    g.translateCanvas(x, y);
    g.rotateCanvas(angle);

    // Legs
    g.lineStyle(2.5, 0x88aacc, 1);
    g.beginPath();
    g.moveTo(-w * 0.55, h * 0.15);
    g.lineTo(-w * 0.75, h * 0.55);
    g.moveTo(w * 0.55, h * 0.15);
    g.lineTo(w * 0.75, h * 0.55);
    g.strokePath();

    // Body
    g.fillStyle(0xddeeff, 1);
    g.fillTriangle(-w * 0.45, -h * 0.35, w * 0.45, -h * 0.35, 0, h * 0.42);

    // Cabin
    g.fillStyle(0x334455, 1);
    g.fillCircle(0, -h * 0.05, w * 0.22);

    // Outline
    g.lineStyle(1.5, 0x112233, 1);
    g.strokeTriangle(-w * 0.45, -h * 0.35, w * 0.45, -h * 0.35, 0, h * 0.42);

    g.restore();

    // Flame
    if (thrusting) {
      f.save();
      f.translateCanvas(x, y);
      f.rotateCanvas(angle);
      f.fillStyle(0xffaa33, 1);
      const fh = 14 + Math.random() * 7;
      f.fillTriangle(-4, h * 0.42, 4, h * 0.42, 0, h * 0.42 + fh);
      f.fillStyle(0xfff066, 1);
      f.fillTriangle(-2, h * 0.42, 2, h * 0.42, 0, h * 0.42 + fh * 0.6);
      f.restore();
    }
  }

  updateUI(info) {
    const vx = info.vx.toFixed(2);
    const vy = info.vy.toFixed(2);
    const angDeg = (info.angle * 180 / Math.PI).toFixed(1);
    const fuel = Math.floor(info.fuel);

    this.ui.speedText.setText(`VX: ${vx.padStart(6)}   VY: ${vy.padStart(6)}   ANGLE: ${angDeg}°`);
    this.ui.fuelText.setText(`FUEL: ${String(fuel).padStart(3)}`);

    if (info.landed) {
      const q = info.landingStats?.quality ?? 0;
      this.ui.statusText.setText(`LANDED — SCORE ${q}`);
      this.ui.statusText.setColor('#55ff99');
    } else if (info.crashed) {
      const reason = info.landingStats?.reason || 'crashed';
      this.ui.statusText.setText(`CRASHED — ${reason.toUpperCase()}`);
      this.ui.statusText.setColor('#ff6666');
    } else {
      this.ui.statusText.setText('');
    }
  }

  showTerminalMessage(info) {
    // The updateUI already shows it; we can flash extra text if wanted
  }
}
