/** ENH-018 049 (FR-049.25, .26): the served math and the re-run list (read only, no approval). */

import { request } from './api';
import type { RerunList, ServingMath } from '@/types/servingMath';

export const servingMathApi = {
  get: () => request<ServingMath>('/serving-math'),
  rerun: () => request<RerunList>('/serving-math/rerun'),
};
