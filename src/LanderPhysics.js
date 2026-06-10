// Pure, testable Lunar Lander physics and game rules.
// No Phaser, no DOM. Used by game scene, tests, and AI trainer.

export const PHYSICS = {
  GRAVITY: 0.008,           // px per frame^2
  THRUST_POWER: 0.018,
  ROTATION_SPEED: 0.0025,   // radians per frame
  MAX_LANDING_VY: 1.8,      // max downward speed for safe land (px/frame)
  MAX_LANDING_VX: 1.2,      // max horizontal
  MAX_LANDING_ANGLE: 0.35,  // ~20 degrees
  FUEL_CONSUMPTION: 0.6,    // per thrust frame
  INITIAL_FUEL: 420,
  WORLD_WIDTH: 800,
  WORLD_HEIGHT: 600,
  LANDER_WIDTH: 18,
  LANDER_HEIGHT: 22,
  PAD_WIDTH: 72,
  PAD_HEIGHT: 8,
  GROUND_Y: 540,
};

// Default landing pad location (center-bottom area)
export const DEFAULT_PAD = {
  x: PHYSICS.WORLD_WIDTH / 2,
  y: PHYSICS.GROUND_Y,
  width: PHYSICS.PAD_WIDTH,
};

export class LanderPhysics {
  constructor(config = {}) {
    this.config = { ...PHYSICS, ...config };
    this.pad = { ...DEFAULT_PAD, ...config.pad };
    this.reset();
  }

  reset(initial = {}) {
    const c = this.config;

    // Support curriculum via difficulty (0 = very easy starts for early training, 1 = full hard random)
    const difficulty = initial.difficulty ?? (initial.training ? 0.35 : 1.0);

    const xSpread = 50 + difficulty * 90;
    const yBase = 85 + difficulty * 45;
    const ySpread = 20 + difficulty * 25;
    const vxSpread = 0.35 + difficulty * 0.6;
    const vyBase = 0.18 + difficulty * 0.35;
    const vySpread = 0.2 + difficulty * 0.25;
    const angleSpread = 0.22 + difficulty * 0.45;
    const vAngleSpread = 0.008 + difficulty * 0.015;

    this.x = initial.x ?? c.WORLD_WIDTH * 0.5 + (Math.random() - 0.5) * xSpread;
    this.y = initial.y ?? yBase + Math.random() * ySpread;
    this.vx = initial.vx ?? (Math.random() - 0.5) * vxSpread;
    this.vy = initial.vy ?? vyBase + Math.random() * vySpread;
    this.angle = initial.angle ?? (Math.random() - 0.5) * angleSpread;
    this.vAngle = initial.vAngle ?? (Math.random() - 0.5) * vAngleSpread;

    this.fuel = initial.fuel ?? c.INITIAL_FUEL;
    this.thrusting = false;
    this.consecutiveThrust = 0;
    this.frame = 0;
    this.landed = false;
    this.crashed = false;
    this.landingStats = null;
    this.groundY = c.GROUND_Y;
    this.pad = { ...this.pad };
  }

  // Returns normalized-ish state vector suitable for NN input.
  // Uses sin/cos(angle) for smooth, continuous angle representation (standard for angular control).
  // 8-dimensional: [dx, dy, vx, vy, sinA, cosA, vAngle, fuelNorm]
  getState() {
    const c = this.config;
    const padCenterX = this.pad.x;
    const dx = (this.x - padCenterX) / (c.WORLD_WIDTH * 0.6);
    const dy = (this.y - this.groundY) / c.WORLD_HEIGHT;
    const vx = this.vx / 3;
    const vy = this.vy / 3;
    const sinA = Math.sin(this.angle);
    const cosA = Math.cos(this.angle);
    const vAngle = this.vAngle / 0.08;
    const fuel = (this.fuel / c.INITIAL_FUEL) * 2 - 1;
    return [dx, dy, vx, vy, sinA, cosA, vAngle, fuel];
  }

  // Discrete action helper for AI: 0=NOOP, 1=THRUST, 2=ROT_LEFT, 3=ROT_RIGHT, 4=THRUST+LEFT, 5=THRUST+RIGHT
  // Or pass object {thrust, left, right}
  step(action) {
    if (this.landed || this.crashed) return this.getInfo();

    const c = this.config;
    let thrust = false;
    let rotL = false;
    let rotR = false;

    if (typeof action === 'number') {
      switch (action) {
        case 1: thrust = true; break;
        case 2: rotL = true; break;
        case 3: rotR = true; break;
        case 4: thrust = true; rotL = true; break;
        case 5: thrust = true; rotR = true; break;
        default: break; // 0 = noop
      }
    } else if (action && typeof action === 'object') {
      thrust = !!action.thrust;
      rotL = !!action.left;
      rotR = !!action.right;
    }

    // Rotation
    const rot = (rotL ? -1 : 0) + (rotR ? 1 : 0);
    this.vAngle += rot * c.ROTATION_SPEED;
    this.angle += this.vAngle;

    // Keep angle in sane range
    if (this.angle > Math.PI) this.angle -= Math.PI * 2;
    if (this.angle < -Math.PI) this.angle += Math.PI * 2;

    // Main thrust
    this.thrusting = false;
    if (thrust && this.fuel > 0) {
      this.thrusting = true;
      this.fuel = Math.max(0, this.fuel - c.FUEL_CONSUMPTION);

      const ax = Math.sin(this.angle) * c.THRUST_POWER;
      const ay = -Math.cos(this.angle) * c.THRUST_POWER;
      this.vx += ax;
      this.vy += ay;
    }

    // Track consecutive main engine thrust frames.
    // Used to reward sustained thrust, which is essential for slowing descent and hovering.
    if (this.thrusting) {
      this.consecutiveThrust = (this.consecutiveThrust || 0) + 1;
    } else {
      this.consecutiveThrust = 0;
    }

    // Gravity
    this.vy += c.GRAVITY;

    // Integrate
    this.x += this.vx;
    this.y += this.vy;
    this.frame += 1;

    // World bounds soft clamp (prevent flying to infinity)
    if (this.x < 20) { this.x = 20; this.vx = Math.max(this.vx, 0); }
    if (this.x > c.WORLD_WIDTH - 20) { this.x = c.WORLD_WIDTH - 20; this.vx = Math.min(this.vx, 0); }
    if (this.y < 30) { this.y = 30; this.vy = Math.max(this.vy, 0.2); }

    // Ground / landing detection
    if (this.y >= this.groundY - c.LANDER_HEIGHT * 0.5) {
      this._handleGroundContact();
    }

    return this.getInfo();
  }

  _handleGroundContact() {
    const c = this.config;
    const padLeft = this.pad.x - this.pad.width / 2;
    const padRight = this.pad.x + this.pad.width / 2;
    const onPad = this.x >= padLeft && this.x <= padRight;

    const absAngle = Math.abs(this.angle);
    const speedOK = Math.abs(this.vy) <= c.MAX_LANDING_VY &&
                    Math.abs(this.vx) <= c.MAX_LANDING_VX;
    const angleOK = absAngle <= c.MAX_LANDING_ANGLE;

    if (onPad && speedOK && angleOK && !this.crashed) {
      // Successful landing
      this.landed = true;
      this.y = this.groundY - c.LANDER_HEIGHT * 0.5;
      this.vx = 0;
      this.vy = 0;
      this.vAngle = 0;
      this.landingStats = {
        vx: this.vx,
        vy: this.vy,
        angle: this.angle,
        fuelLeft: this.fuel,
        frames: this.frame,
        quality: this._computeQuality(),
      };
    } else {
      // Crash
      this.crashed = true;
      this.y = this.groundY - c.LANDER_HEIGHT * 0.5;
      this.vx *= 0.2;
      this.vy = 0;
      this.vAngle *= 0.3;
      this.landingStats = {
        vx: this.vx,
        vy: this.vy,
        angle: this.angle,
        reason: this._crashReason(onPad, speedOK, angleOK),
      };
    }
  }

  _computeQuality() {
    const c = this.config;
    // Lower is better: weighted combination of speeds + angle + fuel remaining
    const vPenalty = Math.abs(this.vx) * 12 + Math.abs(this.vy) * 18;
    const aPenalty = Math.abs(this.angle) * 70;
    const fuelBonus = (this.fuel / c.INITIAL_FUEL) * 40;
    return Math.max(0, Math.round(100 - vPenalty - aPenalty + fuelBonus));
  }

  _crashReason(onPad, speedOK, angleOK) {
    if (!onPad) return 'missed pad';
    if (!speedOK) return 'too fast';
    if (!angleOK) return 'tilted';
    return 'impact';
  }

  getInfo() {
    return {
      x: this.x,
      y: this.y,
      vx: this.vx,
      vy: this.vy,
      angle: this.angle,
      vAngle: this.vAngle,
      fuel: this.fuel,
      thrusting: this.thrusting,
      consecutiveThrust: this.consecutiveThrust,
      landed: this.landed,
      crashed: this.crashed,
      landingStats: this.landingStats,
      pad: this.pad,
    };
  }

  // For AI reward signal during training (called after each step or at terminal)
  // Significantly improved dense shaping so the policy receives useful gradient at almost every step.
  // Extra emphasis on staying upright (low |angle|) at all times, especially when low.
  // Rewards sustained (consecutive) main thrust when falling, plus credit for actually
  // slowing the fall and for hovering (low |vy|) near the pad. A training-time bias in
  // duration sampling further encourages the model to try longer thrust holds.
  computeReward(prevInfo = null) {
    if (this.landed) {
      const q = this.landingStats?.quality ?? 55;
      return 250 + q * 1.8; // very strong positive to reinforce successful behavior
    }
    if (this.crashed) {
      return -140; // consistent strong negative
    }

    const c = this.config;
    const padX = this.pad.x;
    const dx = this.x - padX;
    const dy = this.y - this.groundY; // negative when above ground
    const dist = Math.sqrt(dx * dx + dy * dy);
    const distNorm = Math.min(1.0, dist / 280);

    // Small constant time cost encourages decisive action and quicker landings
    let r = -0.75;

    // Primary: get close to the landing pad (shaped distance)
    r -= distNorm * 2.2;

    // === UPRIGHT EMPHASIS (key improvement for "keeps the lander mostly upright") ===
    const absAngle = Math.abs(this.angle);
    const upright = Math.max(0, 1 - absAngle / 0.85);

    const heightAboveGround = Math.max(5, this.groundY - this.y);
    const proximity = Math.max(0.1, 1 - heightAboveGround / 220); // stronger effect when low

    // Base upright reward, heavily boosted when low or near pad
    r += upright * (4.5 + proximity * 7.5);

    // Extra quadratic penalty for being tilted when low (prevents tumbling near ground)
    if (absAngle > 0.12) {
      const tiltPenalty = (absAngle - 0.12) * (3 + proximity * 12);
      r -= tiltPenalty;
    }

    // Strongly penalize high angular velocity (prevents spinning out of control)
    r -= Math.abs(this.vAngle) * 9.5;

    // When significantly tilted, add a "recover" bonus if we are applying corrective rotation
    // (this helps the policy learn to use left/right thrusters to fix orientation)
    if (absAngle > 0.18) {
      // The sign of vAngle should be opposing the angle for recovery
      const recovering = (this.angle > 0 && this.vAngle < -0.005) ||
                         (this.angle < 0 && this.vAngle > 0.005);
      if (recovering) r += 1.8 * (absAngle / 0.6);
    }

    // Velocity shaping - be much stricter when close or low
    const speed = Math.sqrt(this.vx * this.vx + this.vy * this.vy);
    const speedPenalty = speed * (1.1 + proximity * 2.8);
    r -= speedPenalty;

    // Extra penalty for slamming downward near the pad
    if (this.vy > 0.6) {
      r -= (this.vy - 0.6) * (2.2 + proximity * 3.5);
    }
    // Horizontal speed is dangerous for landing
    if (Math.abs(this.vx) > 0.6) {
      r -= (Math.abs(this.vx) - 0.6) * 2.4;
    }

    // Encourage using the main thruster more often (and for longer) when falling too fast.
    // This increases the rate at which the AI fires the thruster to slow descent.
    if (this.vy > 0.5) {
      if (this.thrusting) {
        // Bonus proportional to descent speed when thrusting (rewards counteracting gravity)
        r += 0.9 * Math.min(this.vy, 3.0);
      } else {
        // Stronger penalty for free-falling (not thrusting when you should)
        r -= 1.5 * (this.vy - 0.5);
      }
    }

    // Reward for slowing the fall (vy becoming smaller/negative) and for hovering (low |vy|)
    // especially near the pad. This makes controlled descent and hovering high-reward behaviors.
    if (prevInfo && typeof prevInfo.vy === 'number') {
      const vySlowed = prevInfo.vy - this.vy; // positive when fall slowed
      if (vySlowed > 0) {
        r += vySlowed * 1.8 * (1 + proximity * 1.5);
      }
    }
    // Bonus for hovering: low vertical speed near the pad (high reward for stable hover)
    if (heightAboveGround < 100 && Math.abs(dx) < 50) {
      const hover = Math.max(0, 2.0 - Math.abs(this.vy));
      r += hover * 3.5;
    }

    // Strong bonus for *sustained* (consecutive) main thrust while falling.
    // This is critical for learning to hold the thruster long enough to brake descent
    // and achieve hover/landing. The bonus scales with consecutive thrust frames,
    // so the duration head is trained to pick longer holds on thrust actions.
    if (this.thrusting && this.vy > 0.3) {
      const consec = Math.min(this.consecutiveThrust || 0, 30);
      r += 0.12 * consec * Math.min(this.vy, 2.5);
    }

    // When far from pad, gently encourage pointing thrust roughly toward the pad
    if (dist > 70) {
      const targetAngle = Math.atan2(dx, -dy); // direction we want to point (nose toward pad)
      let angleErr = Math.abs(this.angle - targetAngle);
      if (angleErr > Math.PI) angleErr = Math.PI * 2 - angleErr;
      r -= Math.min(angleErr, Math.PI * 0.7) * 0.9;
    }

    // Pre-landing "sweet spot" bonus: low, near pad, reasonable vertical speed + good upright
    if (heightAboveGround < 75 && Math.abs(dx) < 55) {
      if (Math.abs(this.vy) < 1.6 && Math.abs(this.vx) < 1.1 && absAngle < 0.3) {
        r += 3.2;
      }
      // extra for being very close and controlled
      if (heightAboveGround < 35 && Math.abs(this.vy) < 1.2) {
        r += 1.8;
      }
    }

    // Small efficiency signal
    if (this.fuel > c.INITIAL_FUEL * 0.35) {
      r += 0.12;
    }

    // Anti-flyaway: discourage sustained upward thrust when already high.
    // Helps the raw policy learn not to "take off" even before live altitude guards kick in.
    // (The live controller also has explicit caps — see LanderAI.js.)
    if (heightAboveGround > 180 && this.vy < -0.1 && this.thrusting) {
      // You are high and still thrusting upward — this often leads to screen exit or fuel waste
      r -= 1.2 * Math.min(3, -this.vy);
    }

    return r;
  }
}

// Helper to map WASD keys to action object for step()
export function keysToAction(keys) {
  // keys: { w: bool, a: bool, d: bool, s?: bool }
  return {
    thrust: !!keys.w,
    left: !!keys.a,
    right: !!keys.d,
  };
}

// Utility: convert action object to discrete for some models
export function actionToDiscrete(action) {
  const t = action.thrust ? 1 : 0;
  const l = action.left ? 1 : 0;
  const r = action.right ? 1 : 0;
  if (t && l) return 4;
  if (t && r) return 5;
  if (t) return 1;
  if (l) return 2;
  if (r) return 3;
  return 0;
}

export default LanderPhysics;
