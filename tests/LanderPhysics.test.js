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










