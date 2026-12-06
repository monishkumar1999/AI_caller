import { useEffect, useRef } from "react";
import * as THREE from "three";

interface Avatar3DCanvasProps {
  isSpeaking: boolean;
  isListening: boolean;
  isThinking: boolean;
  ttsAnalyser?: AnalyserNode | null;
}

/**
 * Compute anatomical 3D Z-depth for a normalized portrait UV coordinate (u in [0,1], v in [0,1]).
 * Coordinates are calibrated to /avatar-presenter.jpg (1:1 front-facing bust).
 */
function computeFaceDepth(u: number, v: number): number {
  const y = 1 - v; // top=0, bottom=1
  let z = 0;

  // Head ellipsoid
  const hx = (u - 0.5) / 0.175;
  const hy = (y - 0.375) / 0.215;
  const hDist2 = hx * hx + hy * hy;
  if (hDist2 < 1) {
    z += Math.sqrt(1 - hDist2) * 0.28;
  }

  // Nose bridge & tip protrusion
  const nx = (u - 0.5) / 0.042;
  const ny = (y - 0.37) / 0.075;
  const nDist2 = nx * nx + ny * ny;
  if (nDist2 < 1) {
    z += Math.pow(1 - nDist2, 1.3) * 0.13;
  }

  // Eye socket slight recess
  for (const exCenter of [0.435, 0.565]) {
    const ex = (u - exCenter) / 0.045;
    const ey = (y - 0.315) / 0.028;
    const eDist2 = ex * ex + ey * ey;
    if (eDist2 < 1) {
      z -= (1 - eDist2) * 0.045;
    }
  }

  // Cheekbone fullness
  for (const cxCenter of [0.405, 0.595]) {
    const cx = (u - cxCenter) / 0.055;
    const cy = (y - 0.385) / 0.05;
    const cDist2 = cx * cx + cy * cy;
    if (cDist2 < 1) {
      z += (1 - cDist2) * 0.045;
    }
  }

  // Lips & chin contour
  const lx = (u - 0.5) / 0.068;
  const ly = (y - 0.442) / 0.025;
  if (lx * lx + ly * ly < 1) {
    z += (1 - (lx * lx + ly * ly)) * 0.055;
  }
  const chx = (u - 0.5) / 0.08;
  const chy = (y - 0.515) / 0.045;
  if (chx * chx + chy * chy < 1) {
    z += (1 - (chx * chx + chy * chy)) * 0.05;
  }

  // Torso / shoulders bust depth
  if (y > 0.54) {
    const tx = (u - 0.5) / 0.42;
    const ty = (y - 0.85) / 0.36;
    const tDist2 = tx * tx + ty * ty;
    if (tDist2 < 1) {
      z += Math.sqrt(1 - tDist2) * 0.2;
    }
  }

  return z;
}

export function Avatar3DCanvas({
  isSpeaking,
  isListening,
  isThinking,
  ttsAnalyser,
}: Avatar3DCanvasProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const stateRef = useRef({ isSpeaking, isListening, isThinking, ttsAnalyser });

  useEffect(() => {
    stateRef.current = { isSpeaking, isListening, isThinking, ttsAnalyser };
  }, [isSpeaking, isListening, isThinking, ttsAnalyser]);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const width = 224;
    const height = 224;

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(32, width / height, 0.1, 20);
    camera.position.set(0, 0.04, 3.65);

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    container.innerHTML = "";
    container.appendChild(renderer.domElement);

    // Studio 3-point lighting
    const hemiLight = new THREE.HemisphereLight(0xdbeafe, 0x0f172a, 1.35);
    scene.add(hemiLight);

    const keyLight = new THREE.DirectionalLight(0xfff7ed, 1.1);
    keyLight.position.set(1.4, 1.8, 3.0);
    scene.add(keyLight);

    const rimLight = new THREE.PointLight(0x38bdf8, 1.4, 8);
    rimLight.position.set(-1.6, 0.8, 1.2);
    scene.add(rimLight);

    const headGroup = new THREE.Group();
    scene.add(headGroup);

    // 80x80 depth-displaced bust mesh
    const segs = 80;
    const geometry = new THREE.PlaneGeometry(2.15, 2.15, segs, segs);
    const posAttr = geometry.attributes.position as THREE.BufferAttribute;
    const uvAttr = geometry.attributes.uv as THREE.BufferAttribute;
    const vertexCount = posAttr.count;

    const basePositions = new Float32Array(vertexCount * 3);
    for (let i = 0; i < vertexCount; i++) {
      const u = uvAttr.getX(i);
      const v = uvAttr.getY(i);
      const z = computeFaceDepth(u, v);
      posAttr.setZ(i, z);
      basePositions[i * 3] = posAttr.getX(i);
      basePositions[i * 3 + 1] = posAttr.getY(i);
      basePositions[i * 3 + 2] = z;
    }
    geometry.computeVertexNormals();

    const textureLoader = new THREE.TextureLoader();
    const portraitTex = textureLoader.load("/avatar-presenter.jpg");
    portraitTex.colorSpace = THREE.SRGBColorSpace;

    const material = new THREE.MeshStandardMaterial({
      map: portraitTex,
      roughness: 0.62,
      metalness: 0.04,
    });

    const bustMesh = new THREE.Mesh(geometry, material);
    headGroup.add(bustMesh);

    // 3D Mouth Interior + Upper Teeth positioned at the exact lip center in 3D space
    // Portrait mouth center: u=0.5 -> x=0, y=0.440 -> v=0.560 -> planeY = (0.560 - 0.5) * 2.15 = +0.129
    const mouthGroup = new THREE.Group();
    const mouthZ = computeFaceDepth(0.5, 0.56) + 0.008;
    mouthGroup.position.set(0, 0.126, mouthZ);
    headGroup.add(mouthGroup);

    const cavityGeo = new THREE.CircleGeometry(0.115, 28);
    const cavityMat = new THREE.MeshBasicMaterial({
      color: 0x160709,
      transparent: true,
      opacity: 0,
    });
    const cavityMesh = new THREE.Mesh(cavityGeo, cavityMat);
    cavityMesh.scale.set(1.0, 0.25, 1);
    mouthGroup.add(cavityMesh);

    const teethGeo = new THREE.PlaneGeometry(0.135, 0.026);
    const teethMat = new THREE.MeshBasicMaterial({
      color: 0xe8dfd5,
      transparent: true,
      opacity: 0,
    });
    const teethMesh = new THREE.Mesh(teethGeo, teethMat);
    teethMesh.position.set(0, 0.012, 0.004);
    mouthGroup.add(teethMesh);

    let animId = 0;
    let phase = 0;
    let smoothedSpeech = 0;
    let ttsData: Uint8Array<ArrayBuffer> | null = null;
    const blinkState = { active: false, progress: 0, nextAt: Date.now() + 2400 };

    const animate = () => {
      phase += 0.05;
      const now = Date.now();
      const { isSpeaking: speaking, isListening: listening, ttsAnalyser: analyser } =
        stateRef.current;

      // Eye blink envelope
      let blinkAmount = 0;
      if (!blinkState.active && now >= blinkState.nextAt) {
        blinkState.active = true;
        blinkState.progress = 0;
      }
      if (blinkState.active) {
        blinkState.progress += 0.14;
        if (blinkState.progress >= 1) {
          blinkState.active = false;
          blinkState.progress = 0;
          blinkState.nextAt = now + 2400 + Math.random() * 2600;
        } else {
          blinkAmount = Math.sin(blinkState.progress * Math.PI);
        }
      }

      // Speech energy from real TTS analyser (or smooth cadence fallback)
      let rawSpeech = 0;
      if (speaking && analyser) {
        if (!ttsData || ttsData.length !== analyser.frequencyBinCount) {
          ttsData = new Uint8Array(analyser.frequencyBinCount);
        }
        analyser.getByteFrequencyData(ttsData);
        let sum = 0;
        const bins = Math.min(28, ttsData.length);
        for (let i = 1; i < bins; i++) {
          sum += ttsData[i];
        }
        rawSpeech = Math.min(1, sum / (bins * 90));
      } else if (speaking) {
        rawSpeech = 0.25 + 0.68 * Math.abs(Math.sin(phase * 3.1) * Math.cos(phase * 1.45));
      }
      smoothedSpeech = smoothedSpeech * 0.42 + rawSpeech * 0.58;

      // Deform 3D face vertices (jaw drop, lip parting, eyelid blink, brow lift)
      const jawDropWorld = speaking ? smoothedSpeech * 0.072 : 0;
      const mouthWidthScale = speaking ? 0.018 * Math.sin(phase * 2.1) : 0;
      const browLiftWorld = speaking ? smoothedSpeech * 0.016 : 0;

      for (let i = 0; i < vertexCount; i++) {
        const bx = basePositions[i * 3];
        const by = basePositions[i * 3 + 1];
        const bz = basePositions[i * 3 + 2];

        const u = uvAttr.getX(i);
        const v = uvAttr.getY(i);
        const y = 1 - v;

        let dx = 0;
        let dy = 0;
        let dz = 0;

        // 1. Jaw & lower-lip 3D articulation (y from 0.440 down to 0.60)
        if (jawDropWorld > 0.001 && y >= 0.44 && y <= 0.62) {
          const xDist = Math.abs(u - 0.5);
          if (xDist < 0.16) {
            const xWeight = Math.cos((xDist / 0.16) * (Math.PI / 2));
            const yT = (y - 0.44) / 0.18;
            const yWeight = 1 - yT;
            dy -= jawDropWorld * xWeight * yWeight;
            dz -= jawDropWorld * 0.28 * xWeight * yWeight; // natural mandible hinge back
            if (y < 0.465 && xDist < 0.07) {
              dx += (u - 0.5) * mouthWidthScale * 2.2;
            }
          }
        }

        // 2. Upper lip slight lift when speaking
        if (jawDropWorld > 0.001 && y >= 0.42 && y < 0.44) {
          const xDist = Math.abs(u - 0.5);
          if (xDist < 0.075) {
            const w = Math.cos((xDist / 0.075) * (Math.PI / 2));
            dy += jawDropWorld * 0.18 * w;
          }
        }

        // 3. Eyelid 3D blink (upper eyelid y: 0.292..0.320)
        if (blinkAmount > 0.01 && y >= 0.288 && y <= 0.322) {
          for (const exCenter of [0.435, 0.565]) {
            const exDist = Math.abs(u - exCenter);
            if (exDist < 0.045) {
              const ew = Math.cos((exDist / 0.045) * (Math.PI / 2));
              const eyWeight = 1 - (y - 0.288) / 0.034;
              dy -= blinkAmount * 0.042 * ew * Math.max(0.25, eyWeight);
              dz += blinkAmount * 0.018 * ew;
            }
          }
        }

        // 4. Expressive brow lift when speaking
        if (browLiftWorld > 0.001 && y >= 0.255 && y <= 0.29) {
          const bxDist = Math.abs(u - 0.5);
          if (bxDist < 0.14) {
            const bw = Math.cos((bxDist / 0.14) * (Math.PI / 2));
            dy += browLiftWorld * bw;
          }
        }

        posAttr.setXYZ(i, bx + dx, by + dy, bz + dz);
      }
      posAttr.needsUpdate = true;

      // Update 3D inner mouth cavity + teeth visibility & scale
      if (speaking && jawDropWorld > 0.005) {
        const openRatio = Math.min(1, jawDropWorld / 0.065);
        cavityMat.opacity = Math.min(0.95, openRatio * 1.15);
        cavityMesh.scale.set(0.95 - mouthWidthScale * 3, 0.18 + openRatio * 0.52, 1);
        cavityMesh.position.y = -jawDropWorld * 0.36;

        teethMat.opacity = openRatio > 0.28 ? Math.min(0.85, (openRatio - 0.28) * 1.4) : 0;
        teethMesh.position.y = 0.006 - jawDropWorld * 0.08;
      } else {
        cavityMat.opacity = 0;
        teethMat.opacity = 0;
      }

      // 3D Head turn, nod, tilt & breathing
      if (speaking) {
        headGroup.rotation.y = Math.sin(phase * 0.7) * 0.11;
        headGroup.rotation.x = Math.sin(phase * 1.3) * 0.05 - smoothedSpeech * 0.04;
        headGroup.rotation.z = Math.cos(phase * 0.55) * 0.035;
        headGroup.position.y = Math.sin(phase * 0.8) * 0.012;
        rimLight.intensity = 1.4 + smoothedSpeech * 1.8;
        rimLight.color.setHex(0x38bdf8);
      } else if (listening) {
        headGroup.rotation.y = Math.sin(phase * 0.45) * 0.05;
        headGroup.rotation.x = 0.03;
        headGroup.rotation.z = 0.025;
        headGroup.position.y = Math.sin(phase * 0.7) * 0.008;
        rimLight.intensity = 1.6;
        rimLight.color.setHex(0xf87171);
      } else {
        headGroup.rotation.y = Math.sin(phase * 0.3) * 0.045;
        headGroup.rotation.x = Math.sin(phase * 0.45) * 0.02;
        headGroup.rotation.z = 0;
        headGroup.position.y = Math.sin(phase * 0.55) * 0.01;
        rimLight.intensity = 1.1;
        rimLight.color.setHex(0x22d3ee);
      }

      renderer.render(scene, camera);
      animId = requestAnimationFrame(animate);
    };

    animId = requestAnimationFrame(animate);

    return () => {
      cancelAnimationFrame(animId);
      geometry.dispose();
      material.dispose();
      portraitTex.dispose();
      cavityGeo.dispose();
      cavityMat.dispose();
      teethGeo.dispose();
      teethMat.dispose();
      renderer.dispose();
    };
  }, []);

  return (
    <div
      ref={containerRef}
      style={{
        width: 224,
        height: 224,
        borderRadius: "50%",
        overflow: "hidden",
        background: "#070d1c",
      }}
    />
  );
}
