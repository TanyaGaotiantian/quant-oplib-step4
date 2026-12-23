import {readFileSync} from 'node:fs';
import {runCertificationRequest} from './certification.mjs';
process.stdout.write(JSON.stringify(runCertificationRequest(readFileSync(0,'utf8')))+'\n');
