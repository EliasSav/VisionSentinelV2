# VisionSentinel - robustness benchmark

| Clip | Scenario | Result | Time to alert | False alarms |
|---|---|---|---|---|
| bikecrash | clean image | ✅ detected | 3.8 s | 0 |
| bikecrash | bird in front of the camera at the impact | ✅ detected | 3.8 s | 0 |
| bikecrash | impact fully covered for 1.6 s | ✅ detected | 3.7 s | 0 |
| bikecrash | rain + drops on the lens | ❌ missed | - | 0 |
| bikecrash | fog | ✅ detected | 7.2 s | 0 |
| bikecrash | night (dark + noise) | ✅ detected | 3.8 s | 0 |
| bikecrash | camera shaking | ✅ detected | 4.4 s | 0 |
| bikecrash | stream interrupted 0.6 s at the impact | ✅ detected (inferred through occlusion) | 3.8 s | 0 |
| intersection | clean image | ✅ detected | 3.3 s | 0 |
| intersection | bird in front of the camera at the impact | ✅ detected | 3.4 s | 0 |
| intersection | impact fully covered for 1.6 s | ❌ missed | - | 0 |
| intersection | rain + drops on the lens | ✅ detected | 3.4 s | 0 |
| intersection | fog | ✅ detected | 3.3 s | 0 |
| intersection | night (dark + noise) | ✅ detected | 3.3 s | 0 |
| intersection | camera shaking | ✅ detected | 3.3 s | 0 |
| intersection | stream interrupted 0.6 s at the impact | ✅ detected (inferred through occlusion) | 4.8 s | 0 |
| dashcam_truck | clean image | ✅ no alarm | - | 0 |
| dashcam_compilation | clean image | ✅ no alarm | - | 0 |
| night_montage | clean image | ✅ no alarm | - | 0 |

**Detected: 14/16** · false alarms: 0 · mean time to alert: 4.0 s
