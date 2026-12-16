import * as THREE from 'three';

const COLORS = {
  pineDark: 0x122923,
  pineMid: 0x1d4036,
  emerald: 0x367965,
  sage: 0x6b927c,
  botanical: 0x86a96d,
  lime: 0xb5e388,
  limeBright: 0xd7eb91,
  cream: 0xf7f8f4,
  amber: 0xd69554
};

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function createCanvasRenderer(canvas) {
  const renderer = new THREE.WebGLRenderer({
    canvas,
    antialias: true,
    alpha: true,
    powerPreference: 'high-performance'
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  return renderer;
}

function attachResponsiveResize(container, camera, renderer) {
  const resize = () => {
    const rect = container.getBoundingClientRect();
    const w = Math.max(1, Math.floor(rect.width));
    const h = Math.max(1, Math.floor(rect.height));
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h, false);
  };
  resize();
  const observer = new ResizeObserver(resize);
  observer.observe(container);
  return () => observer.disconnect();
}

/**
 * Hero 3D Articulated Biomechanical Human Figure
 * Animates through Squat, Forward Lunge, Single-Leg Balance, and Wall Walk.
 */
function createHeroFigureController(canvas, onTelemetry) {
  const container = canvas.parentElement;
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(38, 1, 0.1, 40);
  camera.position.set(0.35, 1.32, 4.15);
  camera.lookAt(0, 0.98, 0);

  let renderer;
  try {
    renderer = createCanvasRenderer(canvas);
  } catch {
    return null;
  }

  const detachResize = attachResponsiveResize(container, camera, renderer);

  // Studio Lighting
  const ambient = new THREE.AmbientLight(0xeaf4e6, 0.95);
  const keyLight = new THREE.DirectionalLight(0xffffff, 1.5);
  keyLight.position.set(3, 5, 4);
  const rimLight = new THREE.DirectionalLight(COLORS.limeBright, 1.15);
  rimLight.position.set(-3.5, 2.5, -2.5);
  const floorBounce = new THREE.PointLight(COLORS.emerald, 1.2, 8);
  floorBounce.position.set(0, 0.2, 1.2);
  scene.add(ambient, keyLight, rimLight, floorBounce);

  const stageGroup = new THREE.Group();
  scene.add(stageGroup);

  // Motion-capture floor rings & calibration grid
  const floorMat1 = new THREE.MeshBasicMaterial({ color: COLORS.emerald, transparent: true, opacity: 0.35, side: THREE.DoubleSide });
  const floorRingOuter = new THREE.Mesh(new THREE.RingGeometry(1.12, 1.15, 64), floorMat1);
  floorRingOuter.rotation.x = -Math.PI / 2;
  stageGroup.add(floorRingOuter);

  const floorRingInner = new THREE.Mesh(
    new THREE.RingGeometry(0.68, 0.7, 48),
    new THREE.MeshBasicMaterial({ color: COLORS.lime, transparent: true, opacity: 0.28, side: THREE.DoubleSide })
  );
  floorRingInner.rotation.x = -Math.PI / 2;
  floorRingInner.position.y = 0.002;
  stageGroup.add(floorRingInner);

  const gridHelper = new THREE.PolarGridHelper(1.12, 12, 4, 48, 0x367965, 0x244f42);
  gridHelper.position.y = 0.001;
  gridHelper.material.transparent = true;
  gridHelper.material.opacity = 0.25;
  stageGroup.add(gridHelper);

  // Orbiting biomechanical landmark particles
  const particleCount = 65;
  const particlePos = new Float32Array(particleCount * 3);
  for (let i = 0; i < particleCount; i++) {
    const angle = (i / particleCount) * Math.PI * 2 + Math.random() * 0.4;
    const radius = 1.2 + Math.random() * 0.95;
    particlePos[i * 3] = Math.cos(angle) * radius;
    particlePos[i * 3 + 1] = 0.15 + Math.random() * 1.9;
    particlePos[i * 3 + 2] = Math.sin(angle) * radius;
  }
  const particleGeo = new THREE.BufferGeometry();
  particleGeo.setAttribute('position', new THREE.BufferAttribute(particlePos, 3));
  const particles = new THREE.Points(
    particleGeo,
    new THREE.PointsMaterial({ color: COLORS.limeBright, size: 0.032, transparent: true, opacity: 0.55 })
  );
  stageGroup.add(particles);

  // Materials for anatomical shell + inner kinematic skeleton
  const bodyShellMat = new THREE.MeshStandardMaterial({
    color: 0x2d6856,
    roughness: 0.35,
    metalness: 0.12,
    transparent: true,
    opacity: 0.42
  });
  const headMat = new THREE.MeshStandardMaterial({
    color: 0x367965,
    roughness: 0.3,
    metalness: 0.15,
    transparent: true,
    opacity: 0.48
  });
  const boneMat = new THREE.MeshBasicMaterial({ color: COLORS.lime });
  const jointMat = new THREE.MeshStandardMaterial({
    color: COLORS.limeBright,
    emissive: COLORS.lime,
    emissiveIntensity: 0.75,
    roughness: 0.2
  });
  const accentJointMat = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    emissive: COLORS.limeBright,
    emissiveIntensity: 1.0,
    roughness: 0.15
  });

  const shellMeshes = [];

  function addJointSphere(parent, radius = 0.034, isPrimary = false) {
    const mesh = new THREE.Mesh(
      new THREE.SphereGeometry(radius, 18, 18),
      isPrimary ? accentJointMat : jointMat
    );
    parent.add(mesh);
    return mesh;
  }

  // Creates a segment starting at (0,0,0) pointing along `dir` of length `len`
  function addSegment(parent, endVec, shellRadius = 0.048, boneRadius = 0.011) {
    const len = endVec.length();
    const mid = endVec.clone().multiplyScalar(0.5);
    const quat = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), endVec.clone().normalize());

    const bone = new THREE.Mesh(new THREE.CylinderGeometry(boneRadius, boneRadius, len, 10), boneMat);
    bone.position.copy(mid);
    bone.quaternion.copy(quat);
    parent.add(bone);

    if (shellRadius > 0) {
      const shell = new THREE.Mesh(
        new THREE.CapsuleGeometry(shellRadius, Math.max(0.02, len - shellRadius * 1.4), 6, 12),
        bodyShellMat
      );
      shell.position.copy(mid);
      shell.quaternion.copy(quat);
      parent.add(shell);
      shellMeshes.push(shell);
    }
  }

  // Hierarchical Rig (units ~ meters, standing height ~ 1.75m)
  const rigRoot = new THREE.Group();
  stageGroup.add(rigRoot);

  const pelvis = new THREE.Group();
  pelvis.position.set(0, 0.96, 0);
  rigRoot.add(pelvis);

  // Pelvis bar
  const lHipPos = new THREE.Vector3(-0.11, 0, 0);
  const rHipPos = new THREE.Vector3(0.11, 0, 0);
  addSegment(pelvis, lHipPos, 0.042, 0.011);
  addSegment(pelvis, rHipPos, 0.042, 0.011);
  addJointSphere(pelvis, 0.028);

  // Spine & Chest
  const spinePivot = new THREE.Group();
  pelvis.add(spinePivot);
  const torsoVec = new THREE.Vector3(0, 0.44, 0);
  addSegment(spinePivot, torsoVec, 0.095, 0.013);

  const chest = new THREE.Group();
  chest.position.copy(torsoVec);
  spinePivot.add(chest);
  addJointSphere(chest, 0.032);

  // Clavicles
  const lShoulderOffset = new THREE.Vector3(-0.18, 0.02, 0);
  const rShoulderOffset = new THREE.Vector3(0.18, 0.02, 0);
  addSegment(chest, lShoulderOffset, 0.04, 0.011);
  addSegment(chest, rShoulderOffset, 0.04, 0.011);

  // Neck & Head
  const neckPivot = new THREE.Group();
  neckPivot.position.set(0, 0.04, 0);
  chest.add(neckPivot);
  addSegment(neckPivot, new THREE.Vector3(0, 0.12, 0), 0.036, 0.01);
  const headMesh = new THREE.Mesh(new THREE.SphereGeometry(0.105, 22, 22), headMat);
  headMesh.position.set(0, 0.22, 0.01);
  headMesh.scale.set(0.88, 1.05, 0.94);
  neckPivot.add(headMesh);
  shellMeshes.push(headMesh);
  // Face / ear landmark hints
  const noseDot = new THREE.Mesh(new THREE.SphereGeometry(0.02, 12, 12), jointMat);
  noseDot.position.set(0, 0.21, 0.1);
  neckPivot.add(noseDot);

  // Arms builder
  function createArm(sideSign, offset) {
    const shoulder = new THREE.Group();
    shoulder.position.copy(offset);
    chest.add(shoulder);
    addJointSphere(shoulder, 0.036, true);

    const upperVec = new THREE.Vector3(sideSign * 0.03, -0.27, 0);
    addSegment(shoulder, upperVec, 0.043, 0.01);

    const elbow = new THREE.Group();
    elbow.position.copy(upperVec);
    shoulder.add(elbow);
    addJointSphere(elbow, 0.03);

    const foreVec = new THREE.Vector3(sideSign * 0.02, -0.25, 0);
    addSegment(elbow, foreVec, 0.035, 0.009);

    const wrist = new THREE.Group();
    wrist.position.copy(foreVec);
    elbow.add(wrist);
    addJointSphere(wrist, 0.025);

    return { shoulder, elbow, wrist };
  }

  const leftArm = createArm(-1, lShoulderOffset);
  const rightArm = createArm(1, rShoulderOffset);

  // Legs builder
  function createLeg(offset) {
    const hip = new THREE.Group();
    hip.position.copy(offset);
    pelvis.add(hip);
    addJointSphere(hip, 0.038, true);

    const thighVec = new THREE.Vector3(0, -0.42, 0);
    addSegment(hip, thighVec, 0.06, 0.012);

    const knee = new THREE.Group();
    knee.position.copy(thighVec);
    hip.add(knee);
    addJointSphere(knee, 0.036, true);

    const shinVec = new THREE.Vector3(0, -0.41, 0);
    addSegment(knee, shinVec, 0.046, 0.011);

    const ankle = new THREE.Group();
    ankle.position.copy(shinVec);
    knee.add(ankle);
    addJointSphere(ankle, 0.027);

    const footVec = new THREE.Vector3(0, -0.05, 0.13);
    addSegment(ankle, footVec, 0.032, 0.009);

    return { hip, knee, ankle };
  }

  const leftLeg = createLeg(lHipPos);
  const rightLeg = createLeg(rHipPos);

  // Active 3D Goniometer Arc Ring (follows primary joint)
  const arcGroup = new THREE.Group();
  stageGroup.add(arcGroup);
  let arcMesh = new THREE.Mesh(
    new THREE.TorusGeometry(0.14, 0.008, 10, 32, Math.PI * 0.65),
    new THREE.MeshBasicMaterial({ color: COLORS.limeBright, transparent: true, opacity: 0.9 })
  );
  arcGroup.add(arcMesh);

  // State & smoothing
  let activeExercise = 'squat';
  let xRayMode = false;
  let paused = false;
  let targetRotY = -0.45;
  let targetRotX = 0.04;
  let currentRotY = -0.45;
  let currentRotX = 0.04;
  let pointerDragging = false;
  let lastPointerX = 0;
  let lastPointerY = 0;
  let animTime = 0;
  let lastFrameTs = performance.now();
  let lastTelemetryEmit = 0;
  let isVisible = true;
  let rafId = null;

  // Pose targets & current smoothed values
  const poseKeys = [
    'pelvisY', 'pelvisZ', 'pelvisRotY', 'spineX', 'spineZ',
    'lHipX', 'lHipZ', 'lKneeX', 'lAnkleX',
    'rHipX', 'rHipZ', 'rKneeX', 'rAnkleX',
    'lShoulderX', 'lShoulderZ', 'lElbowX',
    'rShoulderX', 'rShoulderZ', 'rElbowX'
  ];
  const currentPose = Object.fromEntries(poseKeys.map((k) => [k, 0]));
  currentPose.pelvisY = 0.92;

  function computeExercisePose(ex, t) {
    const p = Object.fromEntries(poseKeys.map((k) => [k, 0]));
    p.pelvisY = 0.92;
    const cycle = (Math.sin(t * 2.1 - Math.PI / 2) + 1) * 0.5; // 0..1 smooth

    if (ex === 'squat') {
      const d = cycle;
      p.pelvisY = lerp(0.92, 0.62, d);
      p.pelvisZ = lerp(0, -0.06, d);
      p.spineX = lerp(0.04, 0.36, d);
      p.lHipX = lerp(-0.05, -1.28, d);
      p.rHipX = p.lHipX;
      p.lKneeX = lerp(0.08, 1.62, d);
      p.rKneeX = p.lKneeX;
      p.lAnkleX = lerp(-0.03, -0.38, d);
      p.rAnkleX = p.lAnkleX;
      p.lShoulderX = lerp(-0.12, -1.38, d);
      p.rShoulderX = p.lShoulderX;
      p.lShoulderZ = -0.1;
      p.rShoulderZ = 0.1;
      p.lElbowX = lerp(-0.2, -0.25, d);
      p.rElbowX = p.lElbowX;
    } else if (ex === 'forward_lunge') {
      const wave = Math.sin(t * 1.45);
      const d = Math.abs(wave);
      const leftFwd = wave >= 0;
      p.pelvisY = lerp(0.92, 0.68, d);
      p.spineX = lerp(0.04, 0.16, d);

      const fwdHip = lerp(-0.05, -1.18, d);
      const fwdKnee = lerp(0.08, 1.45, d);
      const fwdAnkle = lerp(-0.03, -0.28, d);
      const backHip = lerp(0.04, 0.52, d);
      const backKnee = lerp(0.06, 1.15, d);
      const backAnkle = lerp(0, 0.35, d);

      if (leftFwd) {
        p.lHipX = fwdHip; p.lKneeX = fwdKnee; p.lAnkleX = fwdAnkle;
        p.rHipX = backHip; p.rKneeX = backKnee; p.rAnkleX = backAnkle;
      } else {
        p.rHipX = fwdHip; p.rKneeX = fwdKnee; p.rAnkleX = fwdAnkle;
        p.lHipX = backHip; p.lKneeX = backKnee; p.lAnkleX = backAnkle;
      }
      p.lShoulderX = lerp(-0.1, -0.45, d);
      p.rShoulderX = p.lShoulderX;
      p.lShoulderZ = -0.14;
      p.rShoulderZ = 0.14;
      p.lElbowX = -0.55;
      p.rElbowX = -0.55;
    } else if (ex === 'single_leg_balance') {
      const hold = 0.85 + 0.15 * Math.sin(t * 1.6);
      const sway = Math.sin(t * 1.9) * 0.045;
      p.pelvisY = 0.92;
      p.spineZ = sway;
      p.lHipX = -0.04;
      p.lKneeX = 0.06;
      p.rHipX = -1.25 * hold;
      p.rKneeX = 1.48 * hold;
      p.lShoulderZ = -0.42 + sway * 0.8;
      p.rShoulderZ = 0.42 + sway * 0.8;
      p.lElbowX = -0.35;
      p.rElbowX = -0.35;
    } else if (ex === 'wall_walk') {
      const climb = (Math.sin(t * 1.5 - Math.PI / 2) + 1) * 0.5;
      const alt = Math.sin(t * 6.0) * 0.12 * climb;
      p.pelvisY = 0.92;
      p.spineX = lerp(0.02, -0.06, climb);
      p.lHipX = -0.04;
      p.rHipX = -0.04;
      p.lKneeX = 0.06;
      p.rKneeX = 0.06;
      p.lShoulderX = lerp(-0.55, -2.65, climb) + alt;
      p.rShoulderX = lerp(-0.55, -2.65, climb) - alt;
      p.lShoulderZ = -0.14;
      p.rShoulderZ = 0.14;
      p.lElbowX = lerp(-0.85, -0.22, climb);
      p.rElbowX = lerp(-0.85, -0.22, climb);
    }

    return p;
  }

  function applyPose(p) {
    pelvis.position.y = p.pelvisY;
    pelvis.position.z = p.pelvisZ;
    pelvis.rotation.y = p.pelvisRotY;
    spinePivot.rotation.set(p.spineX, 0, p.spineZ);

    leftLeg.hip.rotation.set(p.lHipX, 0, p.lHipZ);
    leftLeg.knee.rotation.set(p.lKneeX, 0, 0);
    leftLeg.ankle.rotation.set(p.lAnkleX, 0, 0);

    rightLeg.hip.rotation.set(p.rHipX, 0, p.rHipZ);
    rightLeg.knee.rotation.set(p.rKneeX, 0, 0);
    rightLeg.ankle.rotation.set(p.rAnkleX, 0, 0);

    leftArm.shoulder.rotation.set(p.lShoulderX, 0, p.lShoulderZ);
    leftArm.elbow.rotation.set(p.lElbowX, 0, 0);
    rightArm.shoulder.rotation.set(p.rShoulderX, 0, p.rShoulderZ);
    rightArm.elbow.rotation.set(p.rElbowX, 0, 0);
  }

  // Pointer interaction on hero canvas
  const onPointerDown = (e) => {
    pointerDragging = true;
    lastPointerX = e.clientX;
    lastPointerY = e.clientY;
    canvas.style.cursor = 'grabbing';
  };
  const onPointerMove = (e) => {
    if (pointerDragging) {
      const dx = e.clientX - lastPointerX;
      const dy = e.clientY - lastPointerY;
      targetRotY += dx * 0.008;
      targetRotX = Math.max(-0.25, Math.min(0.35, targetRotX + dy * 0.004));
      lastPointerX = e.clientX;
      lastPointerY = e.clientY;
    } else {
      const rect = canvas.getBoundingClientRect();
      const nx = (e.clientX - rect.left) / Math.max(1, rect.width) - 0.5;
      const ny = (e.clientY - rect.top) / Math.max(1, rect.height) - 0.5;
      targetRotY = -0.45 + nx * 0.45;
      targetRotX = 0.04 + ny * 0.15;
    }
  };
  const onPointerUp = () => {
    pointerDragging = false;
    canvas.style.cursor = 'grab';
  };
  canvas.style.cursor = 'grab';
  canvas.addEventListener('pointerdown', onPointerDown);
  window.addEventListener('pointermove', onPointerMove);
  window.addEventListener('pointerup', onPointerUp);

  const worldTmp = new THREE.Vector3();

  function renderFrame(now) {
    rafId = requestAnimationFrame(renderFrame);
    if (!isVisible) {
      lastFrameTs = now;
      return;
    }

    const dt = Math.min(0.05, (now - lastFrameTs) / 1000);
    lastFrameTs = now;
    if (!paused) animTime += dt;

    // Gentle idle orbit
    if (!pointerDragging) {
      targetRotY += dt * 0.14;
    }
    currentRotY = lerp(currentRotY, targetRotY, 0.08);
    currentRotX = lerp(currentRotX, targetRotX, 0.08);
    stageGroup.rotation.y = currentRotY;
    stageGroup.rotation.x = currentRotX;

    particles.rotation.y = animTime * 0.08;

    const targetPose = computeExercisePose(activeExercise, animTime);
    for (const k of poseKeys) {
      currentPose[k] = lerp(currentPose[k], targetPose[k], 0.14);
    }
    applyPose(currentPose);

    // Position 3D Goniometer Ring on active primary joint
    let focusJoint = leftLeg.knee;
    let primaryDeg = Math.round(180 - (currentPose.lKneeX * 180) / Math.PI);
    let labelText = 'Knee Angle';
    let symmetryPct = 97;

    if (activeExercise === 'wall_walk') {
      focusJoint = rightArm.shoulder;
      primaryDeg = Math.round((Math.abs(currentPose.rShoulderX) * 180) / Math.PI);
      labelText = 'Shoulder Flex';
      symmetryPct = 95;
    } else if (activeExercise === 'single_leg_balance') {
      focusJoint = rightLeg.hip;
      primaryDeg = Math.round((Math.abs(currentPose.rHipX) * 180) / Math.PI);
      labelText = 'Hip Lift';
      symmetryPct = 91;
    } else if (activeExercise === 'forward_lunge') {
      const useLeft = currentPose.lKneeX >= currentPose.rKneeX;
      focusJoint = useLeft ? leftLeg.knee : rightLeg.knee;
      primaryDeg = Math.round(180 - ((useLeft ? currentPose.lKneeX : currentPose.rKneeX) * 180) / Math.PI);
      labelText = 'Lead Knee';
      symmetryPct = 94;
    }

    rigRoot.updateMatrixWorld(true);
    focusJoint.getWorldPosition(worldTmp);
    stageGroup.worldToLocal(worldTmp);
    arcGroup.position.copy(worldTmp);
    arcGroup.rotation.set(0, Math.PI / 2, animTime * 0.6);

    if (onTelemetry && now - lastTelemetryEmit > 90) {
      lastTelemetryEmit = now;
      onTelemetry({
        exercise: activeExercise,
        label: labelText,
        angleDeg: primaryDeg,
        symmetryPct,
        landmarks: 33
      });
    }

    renderer.render(scene, camera);
  }

  const visObserver = new IntersectionObserver(
    (entries) => {
      isVisible = entries[0]?.isIntersecting ?? true;
    },
    { threshold: 0.05 }
  );
  visObserver.observe(container);

  rafId = requestAnimationFrame(renderFrame);

  return {
    setExercise(ex) {
      activeExercise = ex;
    },
    setXRayMode(enabled) {
      xRayMode = enabled;
      const targetOp = enabled ? 0.07 : 0.42;
      bodyShellMat.opacity = targetOp;
      headMat.opacity = enabled ? 0.1 : 0.48;
      for (const m of shellMeshes) m.visible = !enabled || targetOp > 0;
    },
    setPaused(p) {
      paused = p;
    },
    setActive(active) {
      isVisible = active;
    },
    destroy() {
      if (rafId) cancelAnimationFrame(rafId);
      visObserver.disconnect();
      detachResize();
      canvas.removeEventListener('pointerdown', onPointerDown);
      window.removeEventListener('pointermove', onPointerMove);
      window.removeEventListener('pointerup', onPointerUp);
      renderer.dispose();
    }
  };
}

/**
 * Interactive 3D Joint Goniometer Explorer
 * Allows inspecting Knee Flexion, Shoulder Elevation, and Neck Rotation with an interactive angle slider.
 */
function createJointExplorerController(canvas) {
  const container = canvas.parentElement;
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(36, 1, 0.1, 30);
  camera.position.set(0, 0.18, 3.25);

  let renderer;
  try {
    renderer = createCanvasRenderer(canvas);
  } catch {
    return null;
  }

  const detachResize = attachResponsiveResize(container, camera, renderer);

  const ambient = new THREE.AmbientLight(0xf0f6ee, 1.0);
  const key = new THREE.DirectionalLight(0xffffff, 1.5);
  key.position.set(2.5, 4, 3);
  const rim = new THREE.DirectionalLight(COLORS.limeBright, 1.0);
  rim.position.set(-3, -1, 2);
  scene.add(ambient, key, rim);

  const root = new THREE.Group();
  scene.add(root);

  const boneShellMat = new THREE.MeshStandardMaterial({
    color: 0x2c6856,
    roughness: 0.32,
    metalness: 0.15,
    transparent: true,
    opacity: 0.62
  });
  const cartilageMat = new THREE.MeshStandardMaterial({
    color: COLORS.lime,
    emissive: COLORS.emerald,
    emissiveIntensity: 0.35,
    roughness: 0.25,
    transparent: true,
    opacity: 0.85
  });
  const axisMat = new THREE.MeshBasicMaterial({ color: COLORS.limeBright });
  const ringMat = new THREE.MeshBasicMaterial({ color: COLORS.emerald, transparent: true, opacity: 0.45 });

  // Outer Protractor Ring + Ticks
  const protractorGroup = new THREE.Group();
  root.add(protractorGroup);
  const outerRing = new THREE.Mesh(new THREE.TorusGeometry(0.95, 0.012, 12, 64), ringMat);
  protractorGroup.add(outerRing);

  for (let deg = 0; deg < 360; deg += 15) {
    const rad = (deg * Math.PI) / 180;
    const isMajor = deg % 45 === 0;
    const tick = new THREE.Mesh(
      new THREE.BoxGeometry(isMajor ? 0.08 : 0.04, 0.012, 0.012),
      new THREE.MeshBasicMaterial({ color: isMajor ? COLORS.limeBright : COLORS.sage, transparent: true, opacity: isMajor ? 0.85 : 0.45 })
    );
    tick.position.set(Math.cos(rad) * 0.95, Math.sin(rad) * 0.95, 0);
    tick.rotation.z = rad;
    protractorGroup.add(tick);
  }

  // Proximal (stationary) segment
  const proximalGroup = new THREE.Group();
  root.add(proximalGroup);
  const proxBone = new THREE.Mesh(new THREE.CapsuleGeometry(0.11, 0.62, 8, 16), boneShellMat);
  proxBone.position.set(0, 0.44, 0);
  const proxAxis = new THREE.Mesh(new THREE.CylinderGeometry(0.016, 0.016, 0.78, 12), axisMat);
  proxAxis.position.set(0, 0.42, 0);
  proximalGroup.add(proxBone, proxAxis);

  // Joint Center Capsule / Disc
  const jointHub = new THREE.Mesh(new THREE.SphereGeometry(0.145, 24, 24), cartilageMat);
  const jointHalo = new THREE.Mesh(
    new THREE.TorusGeometry(0.21, 0.012, 10, 40),
    new THREE.MeshBasicMaterial({ color: COLORS.limeBright, transparent: true, opacity: 0.85 })
  );
  root.add(jointHub, jointHalo);

  // Distal (articulating) segment
  const distalPivot = new THREE.Group();
  root.add(distalPivot);
  const distBone = new THREE.Mesh(new THREE.CapsuleGeometry(0.095, 0.62, 8, 16), boneShellMat);
  distBone.position.set(0, -0.44, 0);
  const distAxis = new THREE.Mesh(new THREE.CylinderGeometry(0.015, 0.015, 0.78, 12), axisMat);
  distAxis.position.set(0, -0.42, 0);
  const endMarker = new THREE.Mesh(new THREE.SphereGeometry(0.055, 16, 16), cartilageMat);
  endMarker.position.set(0, -0.82, 0);
  distalPivot.add(distBone, distAxis, endMarker);

  // Dynamic Wedge Arc showing swept ROM angle
  let sweepMesh = null;
  function rebuildSweepArc(angleDeg) {
    if (sweepMesh) {
      root.remove(sweepMesh);
      sweepMesh.geometry.dispose();
    }
    const rad = Math.max(0.05, (Math.abs(angleDeg) * Math.PI) / 180);
    const geo = new THREE.RingGeometry(0.26, 0.56, 36, 1, -Math.PI / 2, rad);
    sweepMesh = new THREE.Mesh(
      geo,
      new THREE.MeshBasicMaterial({ color: COLORS.limeBright, transparent: true, opacity: 0.28, side: THREE.DoubleSide })
    );
    sweepMesh.position.z = -0.02;
    root.add(sweepMesh);
  }

  let mode = 'knee';
  let targetDeg = 75;
  let currentDeg = 75;
  let pointerX = 0;
  let pointerY = 0;
  let isVisible = true;
  let rafId = null;

  rebuildSweepArc(targetDeg);

  const onMove = (e) => {
    const rect = canvas.getBoundingClientRect();
    pointerX = ((e.clientX - rect.left) / Math.max(1, rect.width) - 0.5) * 0.65;
    pointerY = ((e.clientY - rect.top) / Math.max(1, rect.height) - 0.5) * 0.35;
  };
  canvas.addEventListener('pointermove', onMove);

  function render(now) {
    rafId = requestAnimationFrame(render);
    if (!isVisible) return;

    currentDeg = lerp(currentDeg, targetDeg, 0.14);
    const rad = (currentDeg * Math.PI) / 180;

    if (mode === 'knee') {
      proximalGroup.rotation.set(0, 0, 0);
      distalPivot.rotation.set(0, 0, -rad);
      protractorGroup.rotation.set(0, 0, 0);
      root.rotation.y = lerp(root.rotation.y, -0.28 + pointerX, 0.08);
    } else if (mode === 'shoulder') {
      proximalGroup.rotation.set(0, 0, 0);
      distalPivot.rotation.set(0, 0, rad);
      protractorGroup.rotation.set(0, 0, 0);
      root.rotation.y = lerp(root.rotation.y, 0.25 + pointerX, 0.08);
    } else {
      // Neck rotation: axial turn
      proximalGroup.rotation.set(0, 0, 0);
      distalPivot.rotation.set(0, rad, 0);
      protractorGroup.rotation.set(Math.PI / 2.6, 0, 0);
      root.rotation.y = lerp(root.rotation.y, pointerX, 0.08);
    }

    root.rotation.x = lerp(root.rotation.x, 0.08 + pointerY, 0.08);
    jointHalo.rotation.y = now * 0.0012;
    jointHalo.rotation.x = Math.sin(now * 0.0009) * 0.35;

    renderer.render(scene, camera);
  }

  const visObserver = new IntersectionObserver(
    (entries) => {
      isVisible = entries[0]?.isIntersecting ?? true;
    },
    { threshold: 0.05 }
  );
  visObserver.observe(container);

  rafId = requestAnimationFrame(render);

  return {
    setMode(nextMode, defaultDeg) {
      mode = nextMode;
      if (typeof defaultDeg === 'number') {
        targetDeg = defaultDeg;
        rebuildSweepArc(defaultDeg);
      }
    },
    setAngle(deg) {
      targetDeg = deg;
      rebuildSweepArc(deg);
    },
    setActive(active) {
      isVisible = active;
    },
    destroy() {
      if (rafId) cancelAnimationFrame(rafId);
      visObserver.disconnect();
      detachResize();
      canvas.removeEventListener('pointermove', onMove);
      if (sweepMesh) sweepMesh.geometry.dispose();
      renderer.dispose();
    }
  };
}

export function initLandingThreeScenes({ heroCanvas, jointCanvas, onHeroTelemetry }) {
  const hero = heroCanvas ? createHeroFigureController(heroCanvas, onHeroTelemetry) : null;
  const joint = jointCanvas ? createJointExplorerController(jointCanvas) : null;
  return {
    hero,
    joint,
    setActive(active) {
      hero?.setActive(active);
      joint?.setActive(active);
    },
    destroy() {
      hero?.destroy();
      joint?.destroy();
    }
  };
}
