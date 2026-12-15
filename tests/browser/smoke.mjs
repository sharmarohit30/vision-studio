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
} catch(e){await page.screenshot({path:'browser-results/failure.png',fullPage:true});throw e;}
finally{await browser.close();}
