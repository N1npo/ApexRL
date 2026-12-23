# Dashboard C sprites

Original OpenAI ImageGen renders for ApexRL, generated separately on transparent
backgrounds using dashboard-c.png as visual guidance. No screenshot pixels,
third-party marks or live values are embedded. Resampled with System.Drawing.

- wheel.png (768 × 768) has about 2% side clearance and 3–4% vertical
  clearance. Rotate about the canvas centre. Yellow is at twelve o’clock.
- chassis.png (512 × 512) faces up. Keep the 5% side and bottom clearance.
  Overlay tyre centres at x = 10%, 90% and y = 19%, 81% of the full square.
  These anchors cover the suspension ends, including the slightly wider rear.
- tyre.png (224 × 512) has roughly two transparent pixels around the tread.
  The grayscale conversion lifts highlights for tinting. Scale to 16.5% × 37%
  of chassis width, copy, then apply pygame.BLEND_RGB_MULT with the slip colour.
  Rotate front tyres about their centres after tinting.
