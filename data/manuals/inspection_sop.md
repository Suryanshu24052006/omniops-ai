# Automated Inspection SOP (SAMPLE CORPUS - synthetic demo content)

## Severity Levels
- Minor: cosmetic, coil may ship with note. Example: light patches under 50 mm.
- Major: requires downgrade or customer approval. Example: scratches longer than 200 mm.
- Critical: coil is quarantined. Examples: inclusions longer than 5 mm, crazing over more than 10 percent of surface.

## Model Confidence Handling
When the vision model confidence is below 0.50 the detection is flagged low confidence and must be confirmed by a human inspector within 30 minutes. Low-confidence detections are never used to auto-quarantine a coil.

## Escalation
Three or more major defects on the same line within one shift trigger a line stop review by the shift engineer. Any critical defect is escalated to the quality manager immediately.

## Camera Calibration
Inspection cameras are calibrated every 7 days using the reference test strip. Recalibrate immediately after lens cleaning or if the lighting module is replaced.
