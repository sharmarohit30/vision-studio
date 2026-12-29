import { chromium } from 'playwright';
import { writeFile, mkdir } from 'node:fs/promises';
const browser=await chromium.launch({headless:true});
const page=await browser.newPage();
page.on('pageerror', e=>console.error('PAGE ERROR',e.message));
await mkdir('browser-results',{recursive:true});
try {
 const response=await fetch('https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg');
 if(!response.ok)throw new Error('Fixture download failed');
 await writeFile('browser-results/dog.jpg',Buffer.from(await response.arrayBuffer()));
 await page.goto('http://127.0.0.1:8080');
 await page.locator('#image').setInputFiles('browser-results/dog.jpg');
 for(const task of ['classify','detect','segment']){
  await page.locator(`[data-task="${task}"]`).click();
  await page.evaluate(() => { document.querySelector('#status').textContent = 'Starting test'; });
  await page.locator('#run').click();
  await page.waitForFunction(()=>document.querySelector('#status').textContent.startsWith('Complete')||document.querySelector('#status').textContent.startsWith('Could not'),{},{timeout:600000});
  const status=await page.locator('#status').innerText();
  if(!status.startsWith('Complete'))throw new Error(task+': '+status);
  if(!await page.locator('#result').isVisible())throw new Error(task+': missing result');
  const predictions=await page.locator('#predictions').innerText();
  if(!predictions.trim())throw new Error(task+': no predictions');
  await page.screenshot({path:`browser-results/${task}.png`,fullPage:true});
  console.log(JSON.stringify({task,status,predictions}));
 }
 // A nonmatching preset must clear the previous successful segmentation.
 await page.locator('[name=preset]').selectOption('vehicles');
 await page.locator('#run').click();
 await page.waitForFunction(()=>!document.querySelector('#run').disabled, {}, {timeout:120000});
 if ((await page.locator('#status').innerText()) !== 'No matching foreground detected')
  throw new Error('Expected an empty vehicle selection on the dog fixture');
 for (const selector of ['#result', '#jsondownload']) {
  if (await page.locator(selector).isVisible()) throw new Error('Stale segmentation: '+selector);
 }
 // A street scene tests class presence independently of the pet fixture.
 const street = await fetch('https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/assets/bus.jpg');
 if (!street.ok) throw new Error('Street fixture unavailable: '+street.status);
 await page.locator('#image').setInputFiles({
  name:'street.jpg', mimeType:'image/jpeg', buffer:Buffer.from(await street.arrayBuffer())
 });
 await page.locator('[data-task="detect"]').click();
 await page.evaluate(()=>{ document.querySelector('#status').textContent='Starting street test'; });
 await page.locator('#run').click();
 await page.waitForFunction(()=>/^(Complete|Could not)/.test(document.querySelector('#status').textContent),{}, {timeout:120000});
 const labels = await page.locator('#predictions').innerText();
 const missing = ['bus','person'].filter(label=>!labels.toLowerCase().split(/[^a-z]+/).includes(label));
 await page.screenshot({path:'browser-results/street.png',fullPage:true});
 await writeFile('browser-results/street.json', JSON.stringify({labels,missing},null,2));
 if (!(await page.locator('#status').innerText()).startsWith('Complete') || missing.length)
  throw new Error('Street detection failed: '+labels);
} catch(e){await page.screenshot({path:'browser-results/failure.png',fullPage:true});throw e;}
finally{await browser.close();}
