"use client";

import { Canvas } from "@react-three/fiber";
import { CuboidCollider, Physics, RigidBody } from "@react-three/rapier";
import { useMemo } from "react";

/** One body per item the user has dropped off, in the colour of its material. */
const MATERIAL_LOOK: Record<string, { color: string; size: [number, number, number] }> = {
  plastic: { color: "#2f3538", size: [0.9, 0.35, 0.6] },
  metal: { color: "#8f999e", size: [0.7, 0.2, 0.5] },
  PCB: { color: "#1d5c45", size: [0.8, 0.08, 0.55] },
  battery: { color: "#c98a00", size: [0.28, 0.6, 0.28] },
  glass_screen: { color: "#9fbccb", size: [1.0, 0.06, 0.7] },
  unknown: { color: "#6b7478", size: [0.5, 0.5, 0.5] },
};

const W = 3.2, D = 2.2, H = 2.4, T = 0.08;

function Bin() {
  const wall = "#cfd3cc";
  return (
    <RigidBody type="fixed" colliders={false}>
      <CuboidCollider args={[W / 2, T / 2, D / 2]} position={[0, -T / 2, 0]} />
      <CuboidCollider args={[T / 2, H / 2, D / 2]} position={[-W / 2, H / 2, 0]} />
      <CuboidCollider args={[T / 2, H / 2, D / 2]} position={[W / 2, H / 2, 0]} />
      <CuboidCollider args={[W / 2, H / 2, T / 2]} position={[0, H / 2, -D / 2]} />
      <CuboidCollider args={[W / 2, H / 2, T / 2]} position={[0, H / 2, D / 2]} />
      <mesh position={[0, -T / 2, 0]} receiveShadow>
        <boxGeometry args={[W, T, D]} />
        <meshStandardMaterial color="#b7bcb4" />
      </mesh>
      {[-1, 1].map((s) => (
        <mesh key={`x${s}`} position={[(s * W) / 2, H / 2, 0]}>
          <boxGeometry args={[T, H, D]} />
          <meshStandardMaterial color={wall} />
        </mesh>
      ))}
      <mesh position={[0, H / 2, -D / 2]}>
        <boxGeometry args={[W, H, T]} />
        <meshStandardMaterial color={wall} />
      </mesh>
      {/* Front wall is glass so the contents show. */}
      <mesh position={[0, H / 2, D / 2]}>
        <boxGeometry args={[W, H, T]} />
        <meshStandardMaterial color="#dbe8e1" transparent opacity={0.18} />
      </mesh>
    </RigidBody>
  );
}

export default function BinScene({ materials }: { materials: string[] }) {
  const bodies = useMemo(
    () =>
      materials.map((m, i) => {
        // Deterministic scatter so items land in the same place on every visit.
        const r = (n: number) => ((Math.sin((i + 1) * 12.9898 * n) * 43758.5453) % 1 + 1) % 1;
        return {
          key: i,
          look: MATERIAL_LOOK[m] ?? MATERIAL_LOOK.unknown,
          position: [(r(1) - 0.5) * (W - 1.2), 3 + i * 0.5, (r(2) - 0.5) * (D - 1)] as [number, number, number],
          rotation: [r(3) * 3, r(4) * 3, r(5) * 3] as [number, number, number],
        };
      }),
    [materials],
  );

  return (
    <Canvas shadows camera={{ position: [0, 4.2, 6.4], fov: 38 }} dpr={[1, 2]} aria-hidden>
      <ambientLight intensity={0.9} />
      <directionalLight position={[3, 8, 5]} intensity={1.6} castShadow shadow-mapSize={[1024, 1024]} />
      <group position={[0, -0.6, 0]}>
        <Physics gravity={[0, -9.81, 0]}>
          <Bin />
          {bodies.map((b) => (
            <RigidBody key={b.key} position={b.position} rotation={b.rotation} colliders="cuboid" restitution={0.15} friction={0.8}>
              <mesh castShadow receiveShadow>
                <boxGeometry args={b.look.size} />
                <meshStandardMaterial color={b.look.color} roughness={0.6} />
              </mesh>
            </RigidBody>
          ))}
        </Physics>
      </group>
    </Canvas>
  );
}
