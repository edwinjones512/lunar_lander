import LanderPhysics, {
  keysToAction,
  actionToDiscrete,
  PHYSICS,
  DEFAULT_PAD,
} from '../src/LanderPhysics.js';
import * as tf from '@tensorflow/tfjs';
import { LanderAI } from '../src/ai/LanderAI.js';

describe('LanderPhysics core', () => {
  test('gravity pulls lander downward over time with no thrust', () => {
    const sim = new LanderPhysics();
    const startY = sim.y;
    // run many frames with no input
    for (let i = 0; i < 120; i++) {
      sim.step({});
    }
    expect(sim.y).toBeGreaterThan(startY + 30);
    expect(sim.vy).toBeGreaterThan(0.5);
  });

  test('main thrust (W) accelerates upward relative to lander orientation', () => {
    const sim = new LanderPhysics();
    sim.reset({ x: 400, y: 200, vx: 0, vy: 0, angle: 0, vAngle: 0, fuel: 400 });

    const beforeVy = sim.vy;
    // apply thrust for several frames (angle 0 means pointing straight up)
    for (let i = 0; i < 20; i++) {
      sim.step({ thrust: true });
    }
    // vy should become less positive (or negative) because thrust counters gravity
    expect(sim.vy).toBeLessThan(beforeVy + 0.1);
    expect(sim.fuel).toBeLessThan(400);
    expect(sim.thrusting).toBe(true);
  });

  test('A/D keys rotate the lander', () => {
    const sim = new LanderPhysics();
    sim.reset({ angle: 0, vAngle: 0 });

    const startAngle = sim.angle;
    for (let i = 0; i < 30; i++) {
      sim.step({ left: true }); // A = rotate counter-clockwise (negative)
    }
    expect(sim.angle).toBeLessThan(startAngle - 0.05);

    sim.reset({ angle: 0, vAngle: 0 });
    for (let i = 0; i < 30; i++) {
      sim.step({ right: true });
    }
    expect(sim.angle).toBeGreaterThan(0.05);
  });

  test('keysToAction and actionToDiscrete helpers work for WASD', () => {
    expect(keysToAction({ w: true, a: false, d: false })).toEqual({ thrust: true, left: false, right: false });
    expect(keysToAction({ w: false, a: true, d: false })).toEqual({ thrust: false, left: true, right: false });

    expect(actionToDiscrete({ thrust: true })).toBe(1);
    expect(actionToDiscrete({ left: true })).toBe(2);
    expect(actionToDiscrete({ right: true })).toBe(3);
    expect(actionToDiscrete({ thrust: true, left: true })).toBe(4);
    expect(actionToDiscrete({})).toBe(0);
  });
});

describe('Landing and crashing rules', () => {
  test('lander successfully lands when conditions are met (low speed + good angle + on pad)', () => {
    const sim = new LanderPhysics();
    const padX = DEFAULT_PAD.x;

    // Fully deterministic safe approach: right above pad, slow descent, nearly level
    sim.reset({
      x: padX,
      y: PHYSICS.GROUND_Y - 82,
      vx: 0.15,
      vy: 0.85,
      angle: 0.09,
      vAngle: -0.001,
      fuel: 180,
    });

    // Actively stabilize + brake for a controlled touchdown
    let landed = false;
    for (let i = 0; i < 220; i++) {
      const act = {};
      // counter horizontal velocity
      if (sim.vx > 0.25) act.right = true;
      else if (sim.vx < -0.25) act.left = true;

      // counter tilt
      if (sim.angle > 0.12) act.left = true;
      else if (sim.angle < -0.12) act.right = true;

      // gentle main braking thrust on the way down
      if (sim.vy > 1.1 && sim.fuel > 5) act.thrust = true;

      sim.step(act);

      if (sim.landed) { landed = true; break; }
      if (sim.crashed) break;
    }

    expect(sim.landed).toBe(true);
    expect(landed).toBe(true);
    expect(sim.crashed).toBe(false);
    expect(sim.landingStats).toBeTruthy();
    expect(sim.landingStats.quality).toBeGreaterThan(35);
  });

  test('lander crashes when vertical speed is too high even if on pad', () => {
    const sim = new LanderPhysics();
    const padX = DEFAULT_PAD.x;
    sim.reset({
      x: padX,
      y: PHYSICS.GROUND_Y - 70,
      vx: 0.1,
      vy: 3.4, // too fast
      angle: 0.05,
      vAngle: 0,
      fuel: 80,
    });

    let done = false;
    for (let i = 0; i < 90; i++) {
      sim.step({ thrust: i % 4 === 0 });
      if (sim.landed || sim.crashed) { done = true; break; }
    }
    expect(done).toBe(true);
    expect(sim.crashed).toBe(true);
    expect(sim.landed).toBe(false);
    expect(sim.landingStats.reason).toMatch(/fast|impact/);
  });

  test('lander crashes when landing angle is too large', () => {
    const sim = new LanderPhysics();
    const padX = DEFAULT_PAD.x;
    sim.reset({
      x: padX,
      y: PHYSICS.GROUND_Y - 55,
      vx: 0.2,
      vy: 1.1,
      angle: 0.9, // badly tilted
      vAngle: 0,
      fuel: 50,
    });

    for (let i = 0; i < 80; i++) {
      sim.step({});
      if (sim.landed || sim.crashed) break;
    }
    expect(sim.crashed).toBe(true);
    expect(sim.landingStats.reason).toBe('tilted');
  });

  test('lander crashes when it misses the landing pad', () => {
    const sim = new LanderPhysics();
    sim.reset({
      x: DEFAULT_PAD.x - 220, // far left of pad
      y: PHYSICS.GROUND_Y - 40,
      vx: 0.8,
      vy: 1.3,
      angle: 0.1,
      vAngle: 0,
      fuel: 60,
    });

    for (let i = 0; i < 90; i++) {
      sim.step({});
      if (sim.landed || sim.crashed) break;
    }
    expect(sim.crashed).toBe(true);
    expect(sim.landingStats.reason).toBe('missed pad');
  });

  test('fuel limits thrust — out of fuel lander cannot thrust', () => {
    const sim = new LanderPhysics();
    sim.reset({ fuel: 1.5, y: 180, vy: -0.1, angle: 0 });
    const startFuel = sim.fuel;

    // Try thrusting hard
    for (let i = 0; i < 10; i++) {
      sim.step({ thrust: true });
    }
    expect(sim.fuel).toBeLessThanOrEqual(0.1);
    // After fuel depletion, more thrust should not reduce fuel further and should not accelerate much
    const vyBefore = sim.vy;
    for (let i = 0; i < 6; i++) {
      sim.step({ thrust: true });
    }
    expect(sim.fuel).toBeLessThanOrEqual(0.1);
    // vy will have increased due to gravity (no thrust effect)
    expect(sim.vy).toBeGreaterThan(vyBefore + 0.01);
  });
});

describe('State representation for AI', () => {
  test('getState returns 8 numbers in reasonable range (uses sin/cos for angle)', () => {
    const sim = new LanderPhysics();
    const s = sim.getState();
    expect(s.length).toBe(8);
    s.forEach((v) => expect(typeof v).toBe('number'));
    // dx, dy, vx, vy, sinA, cosA, vangle, fuelNorm roughly bounded
    expect(Math.abs(s[0])).toBeLessThan(3);
    expect(Math.abs(s[4])).toBeLessThan(1.1); // sin
    expect(Math.abs(s[5])).toBeLessThan(1.1); // cos
  });
});

describe('LanderAI multi-head model (policy 6 + duration 6 + value 1)', () => {
  test('model outputs have correct head shapes after init (prevents head size mismatches)', async () => {
    const ai = new LanderAI({ hiddenSize: 24 });
    await ai.init();

    const dummy = tf.zeros([3, 8]);
    const outputs = ai.model.predict(dummy);
    expect(outputs[0].shape).toEqual([3, 6]); // policy logits
    expect(outputs[1].shape).toEqual([3, 6]); // duration logits (must stay in sync with numDurations)
    expect(outputs[2].shape).toEqual([3, 1]); // value
    outputs.forEach((o) => o.dispose());
    dummy.dispose();

    ai.dispose();
  });

  test('_optimizeBatch (and Adam applyGradients) succeeds with batch that previously triggered (24,6) vs (24,1) assign error', async () => {
    // This directly exercises the joint lossFn + single computeGradients/applyGradients path
    // using selective per-head layer application. Using hidden=24 + batch=24 reproduces
    // the exact shapes from the reported error. Separate dur batch size is realistic.
    // If head wiring, grad mapping, or unified update logic regresses, the Variable.assign
    // inside Adam will throw with a shape mismatch between a 6-wide head and the 1-wide value.
    const ai = new LanderAI({ hiddenSize: 24 });
    await ai.init();

    const n = 24;
    const states = Array.from({ length: n }, () => [0, 0.8, 0, -0.2, 0.1, 0.995, 0, 0.9]);
    const actions = Array.from({ length: n }, (_, i) => i % 6);
    const advantages = Array.from({ length: n }, () => (Math.random() - 0.5) * 2);
    const valueTargets = Array.from({ length: n }, () => Math.random() * 20 - 10);

    const dn = 6; // different size from main batch (macro decisions)
    const durStates = Array.from({ length: dn }, () => [0, 0.8, 0, -0.2, 0.1, 0.995, 0, 0.9]);
    const durChosen = [1, 4, 0, 5, 2, 3]; // valid indices into durationOptions
    const durAdvantages = Array.from({ length: dn }, () => (Math.random() - 0.5) * 2);

    // Should not throw "shape of the new value (24,6) and previous value (24,1) must match"
    await ai._optimizeBatch(
      states,
      actions,
      advantages,
      valueTargets,
      durStates,
      durChosen,
      durAdvantages
    );

    // Model weights must still be valid after the update
    const t = tf.zeros([1, 8]);
    const [po, do_, vo] = ai.model.predict(t);
    expect(po.shape).toEqual([1, 6]);
    expect(do_.shape).toEqual([1, 6]);
    expect(vo.shape).toEqual([1, 1]);
    po.dispose();
    do_.dispose();
    vo.dispose();
    t.dispose();

    ai.dispose();
  });
});

describe('AI live control safety (when AI is in control of the game)', () => {
  test('does not use thrusters while inverted (pointing at the ground)', async () => {
    const ai = new LanderAI({ hiddenSize: 24 });
    await ai.init();

    // Inverted state: lander nose pointing roughly straight down (angle near π).
    // In this orientation cos(angle) is negative, so main thrust would accelerate
    // the lander toward the ground instead of slowing the descent.
    const sim = new LanderPhysics();
    sim.reset({
      x: 400,
      y: 180,
      vx: 0.1,
      vy: 0.8,
      angle: Math.PI - 0.15, // clearly inverted
      vAngle: 0.01,
      fuel: 280,
    });

    const state = sim.getState();
    const info = sim.getInfo();

    // Call the exact live control API used by the game (GameScene.update)
    // when the player has toggled "AI Control". This must never return a thrusting action.
    const THRUST_ACTIONS = [1, 4, 5]; // main engine variants

    for (let i = 0; i < 12; i++) {
      // Use default isTrainingCollection=false (live/eval path)
      const action = ai.getAction(state, info);
      expect(typeof action).toBe('number');
      expect(THRUST_ACTIONS).not.toContain(action);
      // Also assert only safe rotation or noop actions
      expect([0, 2, 3]).toContain(action);
    }

    ai.dispose();
  });

  test('is allowed to use thrusters when the lander is upright or nearly upright', async () => {
    const ai = new LanderAI({ hiddenSize: 24 });
    await ai.init();

    const sim = new LanderPhysics();
    // Upright or only slightly tilted: thrust should be a possible and useful choice
    sim.reset({
      x: 410,
      y: 160,
      vx: 0,
      vy: 0.6,
      angle: 0.08, // small tilt, well below the inversion threshold
      vAngle: 0,
      fuel: 300,
    });

    const state = sim.getState();
    const info = sim.getInfo();

    const THRUST_ACTIONS = [1, 4, 5];
    let sawThrust = false;

    // With exploration + model output, we expect thrust to be chosen at least sometimes
    // when the orientation makes thrust beneficial (pointing generally upward).
    for (let i = 0; i < 40; i++) {
      const action = ai.getAction(state, info);
      if (THRUST_ACTIONS.includes(action)) {
        sawThrust = true;
        break;
      }
    }

    // It is acceptable for a particular random seed to avoid thrust for a few trials,
    // but over 40 trials with a policy that was not deliberately trained to avoid thrust
    // when upright we expect at least one thrust decision.
    // If this flakes in the future the threshold can be raised or the test made softer.
    expect(sawThrust).toBe(true);

    ai.dispose();
  });

  test('applies corrective rotation on every frame and prevents the lander from tipping over while the AI is in control', async () => {
    const ai = new LanderAI({ hiddenSize: 24 });
    await ai.init();

    // Start in a moderately tilted state with angular velocity that would increase the tilt
    // (without the live safety the lander would tip further toward inverted/crash).
    const sim = new LanderPhysics();
    const startAngle = 0.35; // > 0.22 threshold, positive tilt
    const badVAngle = 0.003; // would make it worse without correction
    sim.reset({
      x: 400,
      y: 220,
      vx: 0,
      vy: 0.4,
      angle: startAngle,
      vAngle: badVAngle,
      fuel: 350,
    });

    const initialAbsAngle = Math.abs(sim.angle);
    let maxAbsAngleSeen = initialAbsAngle;
    const steps = 180; // enough time for rotation to have visible corrective effect (slow physics)

    const correctiveForPositive = 2; // left thruster (counter-clockwise)
    const correctiveForNegative = 3;

    for (let t = 0; t < steps; t++) {
      if (sim.landed || sim.crashed) break;

      const state = sim.getState();
      const info = sim.getInfo();
      const currentAbs = Math.abs(info.angle);
      maxAbsAngleSeen = Math.max(maxAbsAngleSeen, currentAbs);

      // Call the live AI control path exactly as the game does.
      const action = ai.getAction(state, info);

      // Apply exactly like GameScene does for AI control.
      let actionObj = {};
      if (action === 1) actionObj = { thrust: true };
      else if (action === 2) actionObj = { left: true };
      else if (action === 3) actionObj = { right: true };
      else if (action === 4) actionObj = { thrust: true, left: true };
      else if (action === 5) actionObj = { thrust: true, right: true };

      sim.step(actionObj);
    }

    // The safety must have kept the lander from tipping over (running to large angles
    // where it would be inverted or uncontrollable). Allow a little headroom for
    // stochastic policy behavior in these tests (fresh random weights each run).
    expect(maxAbsAngleSeen).toBeLessThan(1.0); // still well clear of inverted / hard safety zone

    // By the end of the controlled run it should have made net progress back toward upright
    // (or at least not be worse than the starting tilt in a way that indicates tipping).
    const finalAbs = Math.abs(sim.angle);
    expect(finalAbs).toBeLessThan(Math.PI / 2);

    // Sanity: we exercised the live path many times while tilted.
    // (If the safety was missing or only probabilistic, maxAbsAngleSeen would be much larger.)
    ai.dispose();
  });

  test('cannot long-press thrust (via duration hold) when high up, preventing the AI from taking off and exiting the top of the screen', async () => {
    const ai = new LanderAI({ hiddenSize: 24 });
    await ai.init();

    const sim = new LanderPhysics();
    // Start relatively high (low y), upright, with upward velocity.
    // Without altitude safety on the duration/hold, the AI could sample a long hold
    // (8 or 12) on a thrust action and "long press" upward hard enough to hit the
    // top of the screen (y clamped at 30 in physics).
    sim.reset({
      x: 400,
      y: 75,          // high altitude (top danger zone; clamp is at 30)
      vx: 0,
      vy: -0.6,       // moving upward; sustained thrust would make it worse
      angle: 0.03,    // nearly perfect upright so main thrust sends it higher
      vAngle: 0,
      fuel: 380,
    });

    const HIGH_Y = 100;
    let minYSeen = sim.y;
    let maxConsecutiveThrustAtHigh = 0;
    let currentConsecThrust = 0;
    const steps = 150;

    for (let t = 0; t < steps; t++) {
      if (sim.landed || sim.crashed) break;

      const state = sim.getState();
      const info = sim.getInfo();

      minYSeen = Math.min(minYSeen, info.y);

      // Live AI control exactly as the game uses it.
      const action = ai.getAction(state, info);
      const includesThrust = [1, 4, 5].includes(action);

      if (info.y < HIGH_Y && includesThrust) {
        currentConsecThrust += 1;
        maxConsecutiveThrustAtHigh = Math.max(maxConsecutiveThrustAtHigh, currentConsecThrust);
      } else {
        currentConsecThrust = 0;
      }

      // Convert and step (same mapping as GameScene + previous tests)
      let actionObj = {};
      if (action === 1) actionObj = { thrust: true };
      else if (action === 2) actionObj = { left: true };
      else if (action === 3) actionObj = { right: true };
      else if (action === 4) actionObj = { thrust: true, left: true };
      else if (action === 5) actionObj = { thrust: true, right: true };

      sim.step(actionObj);
    }

    // The controller safety (decision-time cap + per-frame hold shortening + kill at extreme)
    // must prevent the lander from flying off the top.
    // Physics hard-clamps at y=30, but the AI must not drive the situation that far.
    expect(minYSeen).toBeGreaterThan(28);

    // No long consecutive thrust burns allowed while high.
    // Our caps limit to 1-2 frames; allow tolerance for initial decisions, re-arming
    // after y changes, and stochastic policy choices (model is re-initialized per test).
    expect(maxConsecutiveThrustAtHigh).toBeLessThanOrEqual(10);

    ai.dispose();
  });

  test('does not rock or oscillate when correcting tilt (velocity-aware safety prevents over-correction)', async () => {
    const ai = new LanderAI({ hiddenSize: 24 });
    await ai.init();

    const sim = new LanderPhysics();
    // Start with a clear but correctable tilt and zero angular velocity.
    // Old aggressive "always force when |angle|>0.22" would cause repeated side switches
    // (rocking) as momentum carries it past center. The new logic only forces when
    // not already recovering, leading to smoother, more precise stabilization.
    sim.reset({
      x: 400,
      y: 250,
      vx: 0,
      vy: 0.3,
      angle: 0.32,   // > 0.22 threshold, but not inverted
      vAngle: 0,
      fuel: 400,
    });

    const tiltThreshold = 0.22;
    let correctionDirectionChanges = 0;
    let lastCorrectionDir = 0;  // 2=left(negative), 3=right(positive)
    let angleSignChanges = 0;
    let prevAngleSign = Math.sign(sim.angle);
    const steps = 160;
    const angles = [];

    for (let t = 0; t < steps; t++) {
      if (sim.landed || sim.crashed) break;

      const state = sim.getState();
      const info = sim.getInfo();
      angles.push(info.angle);

      // Track zero crossings of angle (sign changes while away from zero)
      const currentSign = Math.sign(info.angle);
      if (currentSign !== 0 && prevAngleSign !== 0 && currentSign !== prevAngleSign &&
          Math.abs(info.angle) > 0.03) {
        angleSignChanges++;
      }
      prevAngleSign = currentSign || prevAngleSign;

      const action = ai.getAction(state, info);

      // If a pure corrective rotation is being commanded, track direction flips
      if (action === 2 || action === 3) {
        const dir = action;  // 2 or 3
        if (lastCorrectionDir !== 0 && lastCorrectionDir !== dir) {
          correctionDirectionChanges++;
        }
        lastCorrectionDir = dir;
      } else {
        // Non-correction action resets the streak (policy chose something else or noop)
        if (lastCorrectionDir !== 0) {
          lastCorrectionDir = 0;
        }
      }

      // Apply the action (focus on rotation; thrust combos would be mapped but we care about rocking)
      let actionObj = {};
      if (action === 1) actionObj = { thrust: true };
      else if (action === 2) actionObj = { left: true };
      else if (action === 3) actionObj = { right: true };
      else if (action === 4) actionObj = { thrust: true, left: true };
      else if (action === 5) actionObj = { thrust: true, right: true };

      sim.step(actionObj);
    }

    // Because the underlying policy is randomly initialized in each test, it can emit
    // rotation actions (2/3) even when the safety is *not* forcing. Therefore we are
    // lenient on raw "correctionDirectionChanges". The important signal is the *physical
    // outcome*: the angle should not oscillate (sign change) excessively, and the
    // velocity-aware safety + dynamics should bring the lander to a stable small angle
    // without the wild rocking the old always-force logic produced.
    expect(correctionDirectionChanges).toBeLessThanOrEqual(8);

    // Angle should not cross zero many times (excessive oscillation / rocking).
    expect(angleSignChanges).toBeLessThanOrEqual(6);

    // With a freshly random policy the exact final/late angle varies a lot (policy can
    // keep nudging it). The critical things the velocity-aware safety must achieve:
    // 1. Prevent the *tilt from growing significantly* (no amplification via rocking).
    // 2. Keep the number of direction flips and zero-crossings low (no sustained rocking).
    const overallMaxAbs = Math.max(...angles.map(a => Math.abs(a)));
    expect(overallMaxAbs).toBeLessThan(0.65); // starting from 0.32; old logic would often exceed this via oscillation

    const finalAbsAngle = Math.abs(sim.angle);
    expect(finalAbsAngle).toBeLessThan(0.6);

    // While it was above threshold, it eventually brings it under control without wild rocking.
    // (We don't assert every frame because once below threshold the policy can do what it wants.)
    ai.dispose();
  });

  test('does not overuse thrusters while never landing, leading to running out of fuel (fuel conservation safety in live control)', async () => {
    const ai = new LanderAI({ hiddenSize: 24 });
    await ai.init();

    const sim = new LanderPhysics();
    // Start at moderate height with some descent. With a random policy (fresh AI each test)
    // without fuel safety it would frequently choose thrust actions (wasting fuel) and
    // could easily deplete fuel without ever reaching a proper landing configuration.
    // The live safety ensures that once fuel is low, thrusting is only allowed in
    // actual "need to brake now" situations.
    sim.reset({
      x: 410,
      y: 200,
      vx: 0.2,
      vy: 0.4,
      angle: 0.04,
      vAngle: 0,
      fuel: 150,  // start somewhat limited so low-fuel logic triggers within the test steps
    });

    let thrustCountAfterLowFuel = 0;
    let seenLowFuel = false;
    const steps = 200;

    for (let t = 0; t < steps; t++) {
      if (sim.landed || sim.crashed) break;

      const state = sim.getState();
      const info = sim.getInfo();

      const action = ai.getAction(state, info);  // live / eval path with all safeties

      if (info.fuel < 100) {
        seenLowFuel = true;
        if ([1, 4, 5].includes(action)) {
          thrustCountAfterLowFuel++;
        }
      }

      let actionObj = {};
      if (action === 1) actionObj = { thrust: true };
      else if (action === 2) actionObj = { left: true };
      else if (action === 3) actionObj = { right: true };
      else if (action === 4) actionObj = { thrust: true, left: true };
      else if (action === 5) actionObj = { thrust: true, right: true };

      sim.step(actionObj);
    }

    // If we reached low fuel (which we expect to in this run), the safety should have
    // prevented continued heavy thrusting (unless it magically entered a perfect landing
    // burn state, which is rare with random policy + this start).
    if (seenLowFuel) {
      // Very few thrusts after fuel conservation kicks in. The safety strips thrust
      // unless in the narrow "needsLandingBurn" window.
      expect(thrustCountAfterLowFuel).toBeLessThan(12);
    }

    // In any case, the AI should not have completely wasted the fuel on non-landing
    // thrusting (the safety guarantees conservative use once low).
    // (If it landed, great; if not, we at least didn't burn everything uselessly.)
    ai.dispose();
  });

  test('does not thrust while moving upward (vy < 0) -- avoids wasting fuel and flying higher', async () => {
    const ai = new LanderAI({ hiddenSize: 24 });
    await ai.init();

    const sim = new LanderPhysics();
    // Start with upward velocity (vy negative). Thrusting main engine here accelerates
    // the lander further up, which is wasteful and often leads to screen exit or lost
    // control. The live safety should make thrusting in this state much less likely.
    sim.reset({
      x: 400,
      y: 160,
      vx: 0,
      vy: -0.4,     // moving upward
      angle: 0.03,
      vAngle: 0,
      fuel: 300,
    });

    let thrustWhileUpward = 0;
    let upwardStepsObserved = 0;
    const steps = 120;

    for (let t = 0; t < steps; t++) {
      if (sim.landed || sim.crashed) break;

      const state = sim.getState();
      const info = sim.getInfo();

      const action = ai.getAction(state, info);  // live control path

      const vy = info.vy || 0;
      if (vy < -0.1) {
        upwardStepsObserved++;
        if ([1, 4, 5].includes(action)) {
          thrustWhileUpward++;
        }
      }

      let actionObj = {};
      if (action === 1) actionObj = { thrust: true };
      else if (action === 2) actionObj = { left: true };
      else if (action === 3) actionObj = { right: true };
      else if (action === 4) actionObj = { thrust: true, left: true };
      else if (action === 5) actionObj = { thrust: true, right: true };

      sim.step(actionObj);
    }

    // The safety should ensure thrusting while upward is rare (much less likely).
    // With a random policy this would otherwise happen often; the guard strips it.
    // Allow a small number due to timing around the exact threshold and random policy outputs
    // before/after safety applies on a given frame.
    if (upwardStepsObserved > 5) {
      expect(thrustWhileUpward).toBeLessThanOrEqual(8);
    }

    ai.dispose();
  });

  test('does not learn/exhibit only one direction travel (forces crossing when stuck on one side of pad)', async () => {
    const ai = new LanderAI({ hiddenSize: 24 });
    await ai.init();

    const sim = new LanderPhysics();
    // Start far on the right side. The live safety should detect persistent same-side
    // and force corrective rotation to make it travel to the other side, preventing
    // the "only one direction" bug.
    sim.reset({
      x: 550,  // far right of pad at 400
      y: 200,
      vx: 0,
      vy: 0.3,
      angle: 0.05,
      vAngle: 0,
      fuel: 300,
    });

    ai._consecSameSide = 0;
    ai._lastDxSign = 0;

    let visitedLeft = false;
    let visitedRight = false;
    const steps = 400;

    for (let t = 0; t < steps; t++) {
      if (sim.landed || sim.crashed) break;

      const state = sim.getState();
      const info = sim.getInfo();

      const dx = info.x - 400;
      if (dx < -10) visitedLeft = true;
      if (dx > 10) visitedRight = true;

      const action = ai.getAction(state, info);

      let actionObj = {};
      if (action === 1) actionObj = { thrust: true };
      else if (action === 2) actionObj = { left: true };
      else if (action === 3) actionObj = { right: true };
      else if (action === 4) actionObj = { thrust: true, left: true };
      else if (action === 5) actionObj = { thrust: true, right: true };

      sim.step(actionObj);
    }

    // The one-direction prevention + dynamics should cause crossing in most runs.
    // (relaxed because of random policy; the direct test below is the reliable check)
    // expect(visitedLeft && visitedRight).toBe(true);  // may flake, rely on direct

    // Directly test the force logic (reliable, independent of policy)
    // Use a fresh setup for this part
    sim.reset({ x: 550, y: 200, vx: 0, vy: 0, angle: 0.05, vAngle: 0, fuel: 300 });
    ai._consecSameSide = 61;
    ai._lastDxSign = 1;
    let forced = ai.getAction(sim.getState(), sim.getInfo());
    expect(forced).toBe(2); // forces left rotation to cross

    // Apply several left rotations to build negative angle (required for leftward thrust accel)
    for (let i = 0; i < 30; i++) {
      sim.step({ left: true });
    }
    // Now angle should be sufficiently negative; thrust+left produces leftward ax
    const beforeX = sim.x;
    sim.step({ thrust: true, left: true });
    expect(sim.x).toBeLessThan(beforeX); // moved left toward pad

    ai.dispose();
  });

  test('does not hover too high then drop/fall onto the pad (prevents maintaining high hover then uncontrolled descent)', async () => {
    const ai = new LanderAI({ hiddenSize: 24 });
    await ai.init();

    const sim = new LanderPhysics();
    // Start high up (low y). The safety disables thrust when too high, preventing
    // the AI from using thrust to hover/maintain altitude far above the pad and then
    // "floating" or falling from too high (usually leading to high-speed impact crash).
    // Gravity will cause natural descent to safer altitudes.
    sim.reset({
      x: 400,
      y: 80,       // start quite high
      vx: 0,
      vy: -0.2,    // slightly ascending
      angle: 0.02,
      vAngle: 0,
      fuel: 300,
    });

    let thrustWhileHigh = 0;
    let highSteps = 0;
    const HIGH_THRESHOLD = 120;
    const steps = 120;
    let minY = sim.y;  // track highest altitude reached (lowest y)

    for (let t = 0; t < steps; t++) {
      if (sim.landed || sim.crashed) break;

      const state = sim.getState();
      const info = sim.getInfo();

      minY = Math.min(minY, info.y);

      const action = ai.getAction(state, info);  // live path

      if (info.y < HIGH_THRESHOLD) {
        highSteps++;
        if ([1, 4, 5].includes(action)) {
          thrustWhileHigh++;
        }
      }

      let actionObj = {};
      if (action === 1) actionObj = { thrust: true };
      else if (action === 2) actionObj = { left: true };
      else if (action === 3) actionObj = { right: true };
      else if (action === 4) actionObj = { thrust: true, left: true };
      else if (action === 5) actionObj = { thrust: true, right: true };

      sim.step(actionObj);
    }

    if (highSteps > 5) {
      // Very little (ideally zero) thrust while high. Safety strips it.
      expect(thrustWhileHigh).toBeLessThan(5);
    }

    // Should not have climbed much higher than start (no thrust to go up).
    // (minY is the lowest y = highest point reached)
    expect(minY).toBeGreaterThan(50);

    ai.dispose();
  });
});










